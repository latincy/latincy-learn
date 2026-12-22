"""``latincy_exercises`` spaCy component — needs spaCy (the [model] extra), no model.

Docs are hand-built on ``spacy.blank("la")`` so the test is fast and offline;
one optional test loads ``la_core_web_lg`` when it is installed.
"""
from __future__ import annotations

import pytest

spacy = pytest.importorskip("spacy")
from spacy.tokens import Doc  # noqa: E402

import latincy_learn.component  # noqa: E402,F401 — registers the factory on import
from latincy_learn.docs import ExerciseSet  # noqa: E402


def make_doc(nlp, specs, heads=None, deps=None):
    """``specs``: (text, lemma, pos, morph) tuples; optional heads/deps lists."""
    doc = Doc(nlp.vocab, words=[s[0] for s in specs],
              heads=heads, deps=deps or (["dep"] * len(specs) if heads else None))
    for tok, (_t, lemma, pos, morph) in zip(doc, specs):
        tok.lemma_ = lemma
        tok.pos_ = pos
        if morph:
            tok.set_morph(morph)
    if heads is None:                 # a parsed doc derives sentences from its trees
        doc[0].is_sent_start = True
    return doc


# "Romani bella magna gerebant ." / "Galli Romanos timebant ."
SPECS = [
    ("Romani", "Romanus", "PROPN", "Case=Nom|Number=Plur"),
    ("bella", "bellum", "NOUN", "Case=Acc|Number=Plur"),
    ("magna", "magnus", "ADJ", "Case=Acc|Number=Plur"),
    ("gerebant", "gero", "VERB", "Tense=Imp|Number=Plur|Person=3"),
    (".", ".", "PUNCT", ""),
    ("Galli", "Gallus", "PROPN", "Case=Nom|Number=Plur"),
    ("Romanos", "Romanus", "PROPN", "Case=Acc|Number=Plur"),
    ("timebant", "timeo", "VERB", "Tense=Imp|Number=Plur|Person=3"),
    (".", ".", "PUNCT", ""),
]
HEADS = [3, 3, 1, 3, 3, 7, 7, 7, 7]
DEPS = ["nsubj", "obj", "amod", "ROOT", "punct", "nsubj", "obj", "ROOT", "punct"]


@pytest.fixture
def nlp():
    return spacy.blank("la")


class TestComponent:
    def test_sets_doc_extension(self, nlp):
        comp = nlp.add_pipe("latincy_exercises", config={"count_per_type": 2, "seed": "c-1"})
        doc = comp(make_doc(nlp, SPECS, heads=HEADS, deps=DEPS))   # two roots -> two sentences
        drills = doc._.exercises
        assert isinstance(drills, ExerciseSet)
        assert "syntax" in drills.layers and "morph" in drills.layers
        # Without latincy-lexicon a double_cloze blank has only the passage's
        # forms of its lemma, too few in a short doc for three options.
        from latincy_learn.data import lexicon as lx
        expected = {"morph_parse", "dep_click"} | ({"double_cloze"} if lx.available() else set())
        assert expected <= set(drills.types())
        assert "odd_one_out" in drills.skipped          # blank model: no vectors

    def test_types_config_filters(self, nlp):
        comp = nlp.add_pipe("latincy_exercises", config={"types": ["morph_parse"], "seed": "c-2"})
        doc = comp(make_doc(nlp, SPECS, heads=HEADS, deps=DEPS))
        assert doc._.exercises.types() == ["morph_parse"]

    def test_unsegmented_doc_makes_no_sentence_cards(self, nlp):
        """Without sentence boundaries the two sentences are one "sentence"
        with a full stop inside: the sentence gate refuses it."""
        comp = nlp.add_pipe("latincy_exercises", config={"types": ["morph_parse"], "seed": "c-2"})
        doc = comp(make_doc(nlp, SPECS))
        assert doc._.exercises.types() == []

    def test_roundtrip_config(self, nlp, tmp_path):
        comp = nlp.add_pipe("latincy_exercises", config={"types": ["dep_click"], "count_per_type": 3, "seed": "x"})
        comp.to_disk(tmp_path / "comp")
        fresh = nlp.get_pipe("latincy_exercises")
        fresh.types, fresh.count_per_type, fresh.seed = None, 1, None
        fresh.from_disk(tmp_path / "comp")
        assert (fresh.types, fresh.count_per_type, fresh.seed) == (["dep_click"], 3, "x")

    def test_entry_point_registered(self):
        """Discoverable without importing the module — once the package metadata
        is refreshed (``uv sync``); skipped rather than failed before that."""
        from importlib.metadata import entry_points

        names = {ep.name for ep in entry_points(group="spacy_factories")}
        if "latincy_exercises" not in names:
            pytest.skip("spacy_factories entry point not installed yet (run uv sync)")
        assert "latincy_exercises" in names


@pytest.mark.skipif(not spacy.util.is_package("la_core_web_lg"), reason="la_core_web_lg not installed")
def test_with_model():
    nlp = spacy.load("la_core_web_lg")
    nlp.add_pipe("latincy_exercises", config={"count_per_type": 2, "seed": "m-1"})
    # Four people: who_is_who offers one option per name and never one the
    # sentence shows, so three people (two of them in every sentence) are too few.
    doc = nlp("Acrisius, rex Argivorum, filiam Danaen habebat. Danae filium Perseum peperit. "
              "Acrisius autem Perseum timebat; itaque matrem et puerum in arca inclusit. "
              "Iuppiter tamen puerum servavit.")
    drills = doc._.exercises
    assert {"morph", "lemma", "syntax", "entity", "vectors"} <= drills.layers
    from latincy_learn.data import lexicon as lx
    expected = {"mc_cloze", "morph_parse", "dep_click", "who_is_who", "odd_one_out"}
    assert expected | ({"double_cloze"} if lx.available() else set()) <= set(drills.types())
