"""Tests for the latincy-viewer substrate adapter — no spacy, no model.

The fixture dict mirrors latincy-viewer's ``tests/fixtures/mini/data/*.machine.json``
shape exactly (token ids, sent_id grouping, layer bodies), so these tests pin
the cross-repo contract from this side.
"""
from __future__ import annotations

import json

from latincy_learn.data.lexicon import available as lexicon_available
from latincy_learn.data.substrate import (
    SUBSTRATE_TYPES,
    bank_from_substrate,
    read_machine,
)
from latincy_learn.generation import generate_exercises_from_sentences
from tests.conftest import REGIA, parsed_machine


def _ann(target: str, layer: str, body, **extra) -> dict:
    """A substrate annotation record with the provenance fields present."""
    return {
        "target": target,
        "layer": layer,
        "body": body,
        "project": "pipelines",
        "generator": "latincy/la_core_web_lg@3.9.6",
        "agent": "machine",
        "confidence": 0.75,
        "evidence": ["test"],
        "created": "2026-01-01T00:00:00+00:00",
        **extra,
    }


def make_machine(
    *, with_glosses: bool = True, with_syntax: bool = False, extra_sentence: bool = False,
) -> dict:
    """Two sentences, morph+lemma(+gloss)(+syntax) layers, one entity span.

    s1: "Amicitia vera in rebus adversis manet ."
    s2: "Romani bella magna gerebant ."
    s3 (``extra_sentence``): "Galli Romanos timebant ." — two more NORP
    entities, so the passage holds three names of one type.

    ``with_syntax`` stamps a ``syntax`` layer (``{deprel, head_id}``, the
    viewer's body shape; a root's ``head_id`` is ``None``).
    """
    words = [
        # (form, sent, upos, feats, lemma, gloss, deprel, head index)
        ("Amicitia", 1, "NOUN", "Case=Nom|Gender=Fem|Number=Sing", "amicitia", "friendship", "nsubj", 5),
        ("vera", 1, "ADJ", "Case=Nom|Gender=Fem|Number=Sing", "verus", "true, real", "amod", 0),
        ("in", 1, "ADP", "", "in", "", "case", 3),
        ("rebus", 1, "NOUN", "Case=Abl|Gender=Fem|Number=Plur", "res", "thing, matter", "obl", 5),
        ("adversis", 1, "ADJ", "Case=Abl|Gender=Fem|Number=Plur", "adversus", "adverse, opposed", "amod", 3),
        ("manet", 1, "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|Voice=Act", "maneo", "remain, stay", "root", None),
        (".", 1, "PUNCT", "", ".", "", "punct", 5),
        ("Romani", 2, "PROPN", "Case=Nom|Gender=Masc|Number=Plur", "Romanus", "", "nsubj", 10),
        ("bella", 2, "NOUN", "Case=Acc|Gender=Neut|Number=Plur", "bellum", "war", "obj", 10),
        ("magna", 2, "ADJ", "Case=Acc|Gender=Neut|Number=Plur", "magnus", "great, large", "amod", 8),
        ("gerebant", 2, "VERB", "Mood=Ind|Number=Plur|Person=3|Tense=Imp|Voice=Act", "gero", "wage, carry on", "root", None),
        (".", 2, "PUNCT", "", ".", "", "punct", 10),
    ]
    if extra_sentence:
        words += [
            ("Galli", 3, "PROPN", "Case=Nom|Gender=Masc|Number=Plur", "Gallus", "", "nsubj", 14),
            ("Romanos", 3, "PROPN", "Case=Acc|Gender=Masc|Number=Plur", "Romanus", "", "obj", 14),
            ("timebant", 3, "VERB", "Mood=Ind|Number=Plur|Person=3|Tense=Imp|Voice=Act", "timeo", "fear", "root", None),
            (".", 3, "PUNCT", "", ".", "", "punct", 14),
        ]
    tokens: list[dict] = []
    annotations: list[dict] = []
    for idx, (form, sent, upos, feats, lemma, gloss, deprel, head) in enumerate(words):
        tid = f"mn.1.t{idx:03d}"
        tokens.append({
            "id": tid,
            "form": form,
            "index": idx,
            "sent_id": f"mn.1.s{sent}",
            "cts_subref": f"urn:cts:latinLit:test:1@{form}[1]",
        })
        annotations.append(_ann(tid, "morph", {"upos": upos, "feats": feats}))
        annotations.append(
            _ann(tid, "lemma", f"https://w3id.org/latincy/lemma/{lemma}")
        )
        if with_glosses and gloss:
            annotations.append(_ann(tid, "gloss", gloss))
        if with_syntax:
            annotations.append(_ann(tid, "syntax", {
                "deprel": deprel,
                "head_id": f"mn.1.t{head:03d}" if head is not None else None,
                "head_form": words[head][0] if head is not None else None,
            }))
    # Romani is an entity span (NORP).
    annotations.append(_ann("mn.1.t007", "entity", "NORP", span=["mn.1.t007"],
                            mention="Romani"))
    if extra_sentence:
        for tid, mention in (("mn.1.t012", "Galli"), ("mn.1.t013", "Romanos")):
            annotations.append(_ann(tid, "entity", "NORP", span=[tid], mention=mention))
    return {"meta": {"slug": "mn", "section": "1"}, "tokens": tokens,
            "annotations": annotations}


S1 = "Amicitia vera in rebus adversis manet ."
S2 = "Romani bella magna gerebant ."
S3 = "Galli Romanos timebant ."


class TestReadMachine:
    def test_sentences_grouped_in_order(self):
        _, sentences, _, _ = read_machine(make_machine())
        assert sentences == [S1, S2]

    def test_token_projection(self):
        nlp, sentences, _, _ = read_machine(make_machine())
        doc = nlp(S1)
        tok = doc[0]
        assert tok.text == "Amicitia"
        assert tok.pos_ == "NOUN"
        assert tok.lemma_ == "amicitia"
        assert tok.morph.to_dict() == {
            "Case": "Nom", "Gender": "Fem", "Number": "Sing",
        }
        assert tok.has_vector is False
        assert tok.i == 0
        # Sentence-local indices, not passage-global.
        doc2 = nlp(S2)
        assert [t.i for t in doc2] == list(range(5))

    def test_entity_projection(self):
        nlp, _, _, _ = read_machine(make_machine())
        doc2 = nlp(S2)
        assert doc2[0].ent_type_ == "NORP"
        assert doc2[0].ent_iob_ == "B"
        assert doc2[1].ent_type_ == ""
        assert doc2[1].ent_iob_ == "O"

    def test_lexicon_and_glosses(self):
        _, _, lexicon, glosses = read_machine(make_machine())
        # Content words whose form differs from the lemma; PROPN/ADP/PUNCT out.
        assert lexicon == {
            "vera": "verus", "rebus": "res", "adversis": "adversus",
            "manet": "maneo", "bella": "bellum", "magna": "magnus",
            "gerebant": "gero",
        }
        assert glosses["Amicitia"] == "friendship"
        assert glosses["vera"] == "true, real"      # _short_gloss keeps senses
        assert "Romani" not in glosses              # PROPN is not a content word
        assert "in" not in glosses

    def test_cache_hits_exactly(self):
        nlp, sentences, _, _ = read_machine(make_machine())
        assert nlp(S1) is nlp(S1)
        # The full-passage join is registered too (passage_lexicon fallback).
        joined = " ".join(sentences)
        assert len(nlp(joined)) == 12
        assert nlp.misses == 0

    def test_unknown_string_falls_back_without_error(self):
        nlp, _, _, _ = read_machine(make_machine())
        doc = nlp("ignotum verbum")
        assert [t.text for t in doc] == ["ignotum", "verbum"]
        assert doc[0].pos_ == ""            # unannotated -> salience 0
        assert nlp.misses == 1


class TestGenerationNeverMissesCache:
    def test_all_factories_hit_registered_sentences(self):
        nlp, sentences, lexicon, glosses = read_machine(make_machine())
        exercises = generate_exercises_from_sentences(
            sentences, nlp=nlp, types=list(SUBSTRATE_TYPES),
            count_per_type=3, lexicon=lexicon, glosses=glosses,
        )
        assert exercises
        assert nlp.misses == 0


class TestBankFromSubstrate:
    def test_counts_per_type(self):
        """Every requested type is actually produced (the dispatch loop
        swallows factory exceptions, so a dead factory must fail here)."""
        types = ["mc_cloze", "morph_parse", "double_cloze", "dep_click",
                 "who_is_who", "column_match", "match_madness"]

        def counts(machine: dict) -> dict[str, int]:
            bank = bank_from_substrate(machine, types=types, count_per_type=2, seed="t-1")
            out: dict[str, int] = {}
            for ex in bank["exercises"]:
                out[ex["type"]] = out.get(ex["type"], 0) + 1
            assert bank["exercise_count"] == sum(out.values())
            return out

        # Serialized type is the display type ("cloze_mc"), which is what the
        # drill engine dispatches on. REGIA carries every one of these types
        # by itself: three other words in each blank's cell (cloze), each
        # blank's lemma in three cases (double cloze), four people (who is who).
        assert counts(parsed_machine(REGIA)) == {
            "cloze_mc": 2, "morph_parse": 2, "double_cloze": 2, "dep_click": 2,
            "who_is_who": 2, "column_match": 2, "match_madness": 2,
        }
        # The two-sentence machine: no syntax layer (dep_click skipped), one
        # NORP name (who_is_who strict None). Its blank types need
        # latincy-lexicon for their options (a card with fewer than three
        # wrong options is no longer made), so they are not counted here.
        small = counts(make_machine())
        assert {t: small.get(t, 0) for t in ("morph_parse", "column_match", "match_madness",
                                             "dep_click", "who_is_who")} == {
            "morph_parse": 2, "column_match": 2, "match_madness": 2, "dep_click": 0, "who_is_who": 0,
        }

    def test_default_types_all_generate_on_a_parsed_substrate(self):
        """With syntax stamped, the default type list produces every type the
        fixture can support (a dead factory would silently drop out)."""
        bank = bank_from_substrate(make_machine(with_syntax=True, extra_sentence=True),
                                   count_per_type=2, seed="t-all")
        made = {ex["type"] for ex in bank["exercises"]}
        expected = {"morph_parse", "dep_click",
                    "wh_question", "case_function", "form_production", "ending_cloze", "recall"}
        if lexicon_available():
            expected.add("paradigm_sort")  # full mode takes the paradigm from latincy-lexicon
        assert expected <= made
        assert bank["generated_at"]
        # The types that draw their options from the passage need a passage
        # that has them (three sentences do not): see conftest.REGIA.
        bank = bank_from_substrate(parsed_machine(REGIA), count_per_type=2, seed="t-all")
        made = {ex["type"] for ex in bank["exercises"]}
        assert {"cloze_mc", "double_cloze", "who_is_who", "morph_parse", "dep_click"} <= made

    def test_cloze_options_from_passage_pool(self):
        """No vectors: the wrong options are other forms of the passage, in
        the answer's own paradigm cell."""
        nlp, sentences, _, _ = read_machine(parsed_machine(REGIA))
        feats = {t.text.lower(): (t.pos_, t.morph.to_dict()) for s in sentences for t in nlp(s)}
        bank = bank_from_substrate(
            parsed_machine(REGIA), types=["mc_cloze"], count_per_type=2, seed="t-2",
        )
        assert len(bank["exercises"]) == 2
        for ex in bank["exercises"]:
            options = ex["display"]["options"]
            assert len(options) == 4
            assert ex["correct_answer"] in options
            assert options[ex["correct_index"]] == ex["correct_answer"]
            assert "______" in ex["display"]["sentence"]
            pos, answer = feats[ex["correct_answer"].lower()]
            for option in options:
                if option.lower() not in feats:
                    # not a passage form: a passage lemma that latincy-lexicon
                    # inflected to the cell (only when it is installed)
                    assert lexicon_available()
                    continue
                option_pos, option_feats = feats[option.lower()]
                assert option_pos == pos
                assert all(option_feats.get(k) == answer.get(k) for k in ("Case", "Number", "Person", "Tense"))

    def test_cloze_not_padded_on_a_passage_too_small(self):
        """Two sentences cannot give a blank three wrong options in its cell.
        Unless latincy-lexicon inflects some, there is no card (the old
        top-up with any passage form made cards a learner solves by ending)."""
        bank = bank_from_substrate(make_machine(), types=["mc_cloze"], count_per_type=2, seed="t-2")
        assert all(len(ex["display"]["options"]) == 4 for ex in bank["exercises"])
        if not lexicon_available():
            assert bank["exercises"] == []

    def test_morph_parse_expected_matches_feats(self):
        bank = bank_from_substrate(
            make_machine(), types=["morph_parse"], count_per_type=2, seed="t-3",
        )
        assert len(bank["exercises"]) == 2
        feats_by_form = {
            "Amicitia": {"Case": "Nom", "Gender": "Fem", "Number": "Sing"},
            "vera": {"Case": "Nom", "Gender": "Fem", "Number": "Sing"},
            "rebus": {"Case": "Abl", "Gender": "Fem", "Number": "Plur"},
            "adversis": {"Case": "Abl", "Gender": "Fem", "Number": "Plur"},
            "manet": {"Mood": "Ind", "Number": "Sing", "Person": "3",
                      "Tense": "Pres", "Voice": "Act"},
            "Romani": {"Case": "Nom", "Gender": "Masc", "Number": "Plur"},
            "bella": {"Case": "Acc", "Gender": "Neut", "Number": "Plur"},
            "magna": {"Case": "Acc", "Gender": "Neut", "Number": "Plur"},
            "gerebant": {"Mood": "Ind", "Number": "Plur", "Person": "3",
                         "Tense": "Imp", "Voice": "Act"},
        }
        for ex in bank["exercises"]:
            form = ex["display"]["form"]
            expected = ex["expected_morph"]
            assert expected, f"empty expected_morph for {form}"
            source = feats_by_form[form]
            assert "VerbForm" not in expected
            for feature, value in expected.items():
                if feature == "Tense":  # asked by its traditional name
                    assert value == {"Pres": "present", "Imp": "imperfect"}[source[feature]]
                else:
                    assert source[feature] == value

    def test_column_match_uses_glosses(self):
        bank = bank_from_substrate(
            make_machine(), types=["column_match"], count_per_type=1, seed="t-4",
        )
        (ex,) = bank["exercises"]
        assert "English meaning" in ex["display"]["instruction"]
        gloss_values = {
            "friendship", "true, real", "thing, matter", "adverse, opposed",
            "remain, stay", "war", "great, large", "wage, carry on",
        }
        for pair in ex["pairs"]:
            assert pair["lemma"] in gloss_values

    def test_column_match_skipped_without_glosses_or_hard_lemmas(self):
        """No gloss layer and only transparently inflected forms (vera -> verus,
        manet -> maneo, ...): the match drill is a giveaway, so none is emitted —
        and starter-lexicon filler never leaks into a substrate bank."""
        bank = bank_from_substrate(
            make_machine(with_glosses=False),
            types=["column_match"], count_per_type=1, seed="t-5",
        )
        assert bank["exercises"] == []

    def test_seed_reproducible(self):
        a = bank_from_substrate(make_machine(), count_per_type=2, seed="mn-1")
        b = bank_from_substrate(make_machine(), count_per_type=2, seed="mn-1")
        assert json.dumps(a["exercises"]) == json.dumps(b["exercises"])

    def test_different_seeds_can_differ(self):
        """Not a hard guarantee per-call, but the seed must actually be used:
        across many exercises two seeds should not collide completely."""
        a = bank_from_substrate(make_machine(), count_per_type=3, seed="mn-1")
        b = bank_from_substrate(make_machine(), count_per_type=3, seed="mn-2")
        assert json.dumps(a["exercises"]) != json.dumps(b["exercises"])

    def test_empty_machine_yields_empty_bank(self):
        bank = bank_from_substrate({"meta": {}, "tokens": [], "annotations": []})
        assert bank["exercise_count"] == 0
        assert bank["exercises"] == []
