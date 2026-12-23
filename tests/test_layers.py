"""Capability map: exercise types as projections of annotation layers."""
from __future__ import annotations

from latincy_learn.base import Exercise
from latincy_learn.data.substrate import (
    SUBSTRATE_TYPES,
    bank_from_substrate,
    read_machine,
    substrate_layers,
)
from latincy_learn.generation import (
    ALL_TYPES,
    LAYER_UNLOCK,
    _TYPE_CLASS,
    available_types,
    required_layers,
)
from tests.test_substrate import S1, S2, make_machine


class TestRequiredLayers:
    def test_every_registered_type_declares_layers(self):
        for name in ALL_TYPES:
            assert name in _TYPE_CLASS, name
            assert issubclass(_TYPE_CLASS[name], Exercise)
            # Only text-only drills (recall, sentence_tiles) may need no annotation layer.
            assert required_layers(name) or name in ("recall", "sentence_tiles"), f"{name} declares no layers"

    def test_known_projections(self):
        assert required_layers("mc_cloze") == {"morph", "lemma"}
        assert required_layers("morph_parse") == {"morph"}
        assert required_layers("column_match") == {"lemma"}
        assert required_layers("free_translation") == {"gloss"}
        assert required_layers("tile_assembly") == {"parallel"}

    def test_unknown_type_needs_nothing(self):
        assert required_layers("no_such_type") == frozenset()

    def test_every_required_layer_has_an_unlock_entry(self):
        for cls in _TYPE_CLASS.values():
            for layer in cls.REQUIRED_LAYERS:
                assert layer in LAYER_UNLOCK, layer


class TestAvailableTypes:
    def test_splits_ok_and_skipped(self):
        ok, skipped = available_types(
            ["mc_cloze", "free_translation", "tile_assembly"], {"morph", "lemma"},
        )
        assert ok == ["mc_cloze"]
        assert skipped == {
            "free_translation": {"missing": ["gloss"], "unlock": "gloss"},
            "tile_assembly": {"missing": ["parallel"], "unlock": None},
        }

    def test_order_preserved(self):
        ok, _ = available_types(["morph_parse", "mc_cloze"], {"morph", "lemma"})
        assert ok == ["morph_parse", "mc_cloze"]


class TestSubstrateLayers:
    def test_layers_present(self):
        assert substrate_layers(make_machine()) == {"morph", "lemma", "gloss", "entity"}
        assert substrate_layers(make_machine(with_glosses=False)) == {"morph", "lemma", "entity"}
        assert "syntax" in substrate_layers(make_machine(with_syntax=True))
        assert substrate_layers({}) == frozenset()

    def test_read_machine_records_layers(self):
        nlp, _, _, _ = read_machine(make_machine(with_syntax=True))
        assert nlp.layers == {"morph", "lemma", "gloss", "entity", "syntax"}
        assert nlp.vocab is None


class TestSyntaxProjection:
    def test_heads_and_children(self):
        nlp, _, _, _ = read_machine(make_machine(with_syntax=True))
        s1 = nlp(S1)
        amicitia, vera, rebus, manet = s1[0], s1[1], s1[3], s1[5]
        assert amicitia.dep_ == "nsubj" and amicitia.head is manet
        assert vera.dep_ == "amod" and vera.head is amicitia
        assert manet.dep_ == "root" and manet.head is manet       # spaCy root convention
        assert [t.text for t in manet.children] == ["Amicitia", "rebus", "."]
        assert rebus.children == [s1[2], s1[4]]                     # in, adversis
        s2 = nlp(S2)
        assert s2[1].dep_ == "obj" and s2[1].head is s2[3]

    def test_no_syntax_layer_means_roots_everywhere(self):
        nlp, _, _, _ = read_machine(make_machine())
        for t in nlp(S1):
            assert t.dep_ == "" and t.head is t and t.children == []

    def test_passage_join_carries_deprel(self):
        nlp, sentences, _, _ = read_machine(make_machine(with_syntax=True))
        joined = nlp(" ".join(sentences))
        assert [t.dep_ for t in joined][:3] == ["nsubj", "amod", "case"]


class TestBankFiltering:
    def test_skips_types_the_substrate_cannot_answer(self, capsys):
        bank = bank_from_substrate(
            make_machine(with_glosses=False),
            types=["morph_parse", "free_translation"], count_per_type=1, seed="l-1",
        )
        assert {e["type"] for e in bank["exercises"]} == {"morph_parse"}
        assert [l for l in bank["layers"] if l != "lexicon"] == ["entity", "lemma", "morph"]
        assert bank["skipped"] == {
            "free_translation": {"missing": ["gloss"], "unlock": "gloss"},
        }
        err = capsys.readouterr().err
        assert "skipping free_translation" in err
        assert "add 'gloss' to reader.toml components" in err

    def test_nothing_requested_is_available(self, capsys):
        bank = bank_from_substrate(make_machine(), types=["tile_assembly"], seed="l-2")
        assert bank["exercises"] == [] and bank["exercise_count"] == 0
        assert bank["skipped"]["tile_assembly"]["unlock"] is None
        assert "reader.toml" not in capsys.readouterr().err   # no component can unlock it

    def test_default_types_all_available_on_full_substrate(self):
        # morph+lemma+gloss+entity+syntax, plus the lexicon resource
        layers = substrate_layers(make_machine(with_syntax=True)) | {"lexicon"}
        ok, skipped = available_types(SUBSTRATE_TYPES, layers)
        # all but collocation_pair, which needs the viewer's collocation component
        assert list(ok) == [t for t in SUBSTRATE_TYPES if t != "collocation_pair"]
        assert skipped == {"collocation_pair": {"missing": ["collocation"], "unlock": "collocation"}}

    def test_default_types_on_unparsed_substrate(self):
        ok, skipped = available_types(SUBSTRATE_TYPES, substrate_layers(make_machine()) | {"lexicon"})
        skipped.pop("collocation_pair")
        assert set(skipped) == {"dep_click", "wh_question", "case_function", "word_order",
                                "ending_cloze", "relative_pronoun", "relative_rewrite",
                                "participle_rewrite"}
        assert all(v == {"missing": ["syntax"], "unlock": "parser"} for v in skipped.values())

    def test_default_types_without_lexicon(self):
        _, skipped = available_types(SUBSTRATE_TYPES, substrate_layers(make_machine(with_syntax=True)))
        skipped.pop("collocation_pair")
        assert set(skipped) == {"transform", "principal_parts", "principal_parts_extended", "decline_typed", "synopsis",
                                "participle_rewrite"}
        assert all(v["install"] == "latincy-learn[lexicon]" for v in skipped.values())


def test_single_sentence_substrate_keeps_its_tree():
    """Regression: the passage-join copy (flat, no heads) must not overwrite a
    one-sentence passage's parse — it is registered under the same string."""
    from tests.conftest import make_parsed

    nlp, s = make_parsed([[
        ("puer", "puer", "NOUN", "Case=Nom|Number=Sing", "nsubj", 1, ""),
        ("currit", "curro", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres", "root", None, ""),
    ]])
    doc = nlp(s[0])
    assert doc[0].head is doc[1] and doc[1].children == [doc[0]]
