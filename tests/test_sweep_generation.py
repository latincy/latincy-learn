"""Regressions from the 2026-12-04 card-quality sweep, sections B and E:
the sentence gate and the options of the blank / name / gloss types.

Passages go through the model-free substrate path (``tests.conftest``);
``no_lexicon`` switches latincy-lexicon off so the passage-only behavior is
pinned whether or not the extra is installed.
"""
from __future__ import annotations

import json
import random

import pytest

from latincy_learn import generation as gen
from latincy_learn.bank import serialize_exercise
from latincy_learn.data import lexicon
from latincy_learn.data.substrate import bank_from_substrate, read_machine
from latincy_learn.data.vocabulary import VocabularyData
from latincy_learn.text import fold
from tests.conftest import PERSEUS, REGIA, parsed_machine
from tests.test_substrate import make_machine

_V3 = "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin"


def make_parsed(sentences: list[list[tuple]]) -> tuple:
    """``(nlp, sentence strings)`` for rows with or without a gloss field."""
    nlp, strings, _, _ = read_machine(parsed_machine(sentences))
    return nlp, strings


def _n(case: str, gender: str = "Masc", number: str = "Sing") -> str:
    return f"Case={case}|Gender={gender}|Number={number}"


@pytest.fixture
def no_lexicon(monkeypatch):
    monkeypatch.setattr(lexicon, "available", lambda: False)
    monkeypatch.setattr(lexicon, "inflect", lambda *a, **k: [])
    monkeypatch.setattr(lexicon, "paradigm", lambda *a, **k: [])


@pytest.fixture
def regia():
    nlp, sentences = make_parsed(REGIA)
    return nlp, sentences, gen.passage_pool(nlp, sentences)


def _words(sentence: str) -> list[tuple]:
    """Untagged rows for gate tests: the gate reads only the token texts."""
    return [(w, w.lower(), "X", "", "dep", None, "") for w in sentence.split()]


# -- B. the sentence gate ------------------------------------------------------


class TestSentenceGate:
    @pytest.mark.parametrize("sentence", [
        "[ Eorum una pars initium capit a flumine Rhodano .",          # editorial bracket
        "] Apud Heluetios longe nobilissimus fuit Orgetorix .",
        "uergit ad septentriones . Belgae ab extremis finibus oriuntur .",   # two sentences left as one
        "quid dicis ? nihil dico .",
        "pontifex maximus Ti. T itum Gracchum interfecit :",           # stray letter (broken source line)
        "quod C. G aius Seruilius Maelium occidit .",
        " ".join(["uerbum"] * 41) + " .",                             # over the cap
    ])
    def test_refused(self, sentence):
        nlp, (s,) = make_parsed([_words(sentence)])
        assert not gen.sentence_ok(nlp(s))

    @pytest.mark.parametrize("sentence", [
        "Gallia est omnis diuisa in partes tres .",
        "O tempora , o mores !",                                       # o, a, e are words
        "A Garumna flumine ad montes pertinet ;",
        "uir amplissimus P. Scipio Gracchum interfecit :",             # an initial with its stop
        "uir amplissimus P . Scipio Gracchum interfecit :",            # ... split off by the tokenizer
        " ".join(["uerbum"] * 40) + " .",
    ])
    def test_passed(self, sentence):
        nlp, (s,) = make_parsed([_words(sentence)])
        assert gen.sentence_ok(nlp(s))

    def test_numeral_letter_is_no_stray(self):
        rows = [("legio", "legio", "NOUN", _n("Nom", "Fem"), "nsubj", 2, ""),
                ("X", "X", "NUM", "", "nummod", 0, ""),
                ("uenit", "uenio", "VERB", _V3, "root", None, "")]
        nlp, (s,) = make_parsed([rows])
        assert gen.sentence_ok(nlp(s))

    def test_no_sentence_factory_sees_a_refused_sentence(self, no_lexicon):
        bracketed = [("[", "[", "PUNCT", "", "punct", 2, "")] + [tuple(r[:7]) for r in REGIA[3]]
        nlp, sentences = make_parsed([bracketed, *REGIA])
        made = gen.generate_exercises_from_sentences(
            sentences, nlp=nlp, types=["mc_cloze", "morph_parse", "double_cloze", "dep_click", "who_is_who"],
            count_per_type=10,
        )
        assert made
        for ex in made:
            shown = ex.present()
            text = shown.get("sentence") or " ".join(shown.get("tokens", []))
            assert "[" not in text

    def test_gate_error_keeps_the_sentence(self):
        """A doc the gate cannot read is left to the factories, not dropped."""
        class Broken:
            def __call__(self, text):
                raise RuntimeError("no doc")

        assert gen._passes_gate(Broken(), "x") is True

    def test_has_finite_root(self):
        nlp, sentences = make_parsed(PERSEUS + [
            # "Hannibal , Hamilcaris filius ." (a heading)
            [("Hannibal", "Hannibal", "PROPN", _n("Nom"), "root", None, "PERSON"),
             (",", ",", "PUNCT", "", "punct", 3, ""),
             ("Hamilcaris", "Hamilcar", "PROPN", _n("Gen"), "nmod", 3, "PERSON"),
             ("filius", "filius", "NOUN", _n("Nom"), "appos", 0, ""),
             (".", ".", "PUNCT", "", "punct", 0, "")],
            # "fortissimi sunt Belgae ." (a finite copula makes the predicate)
            [("fortissimi", "fortis", "ADJ", _n("Nom", number="Plur"), "root", None, ""),
             ("sunt", "sum", "AUX", "Mood=Ind|Number=Plur|Person=3|Tense=Pres|VerbForm=Fin", "cop", 0, ""),
             ("Belgae", "Belgae", "PROPN", _n("Nom", number="Plur"), "nsubj", 0, "NORP"),
             (".", ".", "PUNCT", "", "punct", 0, "")],
        ])
        assert all(gen.has_finite_root(nlp(s)) for s in sentences[:5])
        assert not gen.has_finite_root(nlp(sentences[5]))
        assert gen.has_finite_root(nlp(sentences[6]))
        plain, _, _, _ = read_machine(make_machine())      # no syntax layer: nothing to judge by
        assert gen.has_finite_root(plain("Romani bella magna gerebant ."))


# -- E1. cloze_mc: options in the answer's paradigm cell ------------------------


class TestClozeDistractors:
    def test_options_share_the_cell_and_come_from_the_passage(self, regia, no_lexicon):
        nlp, sentences, pool = regia
        by_form = {fold(e["text"]): e for e in pool}
        made = 0
        for seed in range(8):
            random.seed(seed)
            for sentence in sentences:
                ex = gen.make_cloze_exercise(nlp, sentence, passage_tokens=pool)
                assert ex is not None, sentence
                made += 1
                target = ex._target_token
                options = ex.present()["options"]
                assert len(options) == 4 and len({fold(o) for o in options}) == 4
                in_sentence = {fold(t.text) for t in nlp(sentence)}
                for option in options:
                    if option == target.text:
                        continue
                    entry = by_form[fold(option)]                  # a form the passage has
                    assert fold(option) not in in_sentence
                    assert entry["pos"] == target.pos_ and not entry["name"]
                    assert fold(entry["lemma"]) != fold(target.lemma_)
                    cell = gen._cell(target.pos_, lexicon.canonical(target.morph.to_dict()))
                    assert all(entry["feats"].get(k) == v for k, v in cell.items())
        assert made

    def test_fewer_than_three_distractors_is_no_card(self, no_lexicon):
        """Two sentences cannot fill any cell three times over: no card, where
        there used to be one padded with any passage form."""
        nlp, sentences, _, _ = read_machine(make_machine())
        pool = gen.passage_pool(nlp, sentences)
        assert all(gen.make_cloze_exercise(nlp, s, passage_tokens=pool) is None for s in sentences)
        assert gen.make_cloze_exercise(nlp, sentences[0]) is None        # no passage, no vocabulary

    def test_needs_no_vectors(self, regia, no_lexicon):
        """floret tables raise on ``most_similar``; nothing here asks them."""
        nlp, sentences, pool = regia

        class Vectors:
            shape = (10, 3)

            def most_similar(self, *a, **k):
                raise ValueError("[E858] The floret vector table does not support this operation.")

        nlp.vocab = type("Vocab", (), {"vectors": Vectors()})()
        assert gen.make_cloze_exercise(nlp, sentences[0], passage_tokens=pool) is not None

    def test_adverbs_names_and_repeated_forms_are_not_blanked(self):
        rows = [
            ("Semper", "semper", "ADV", "", "advmod", 4, ""),
            ("Matrona", "matrona", "NOUN", _n("Nom", "Fem"), "nsubj", 4, "LOC"),       # a name the tagger missed
            ("Perseum", "Perseus", "PROPN", _n("Acc"), "obj", 4, "PERSON"),
            ("populus", "populus", "NOUN", _n("Nom"), "nsubj", 4, ""),
            ("timebat", "timeo", "VERB", _V3, "root", None, ""),
            ("populus", "populus", "NOUN", _n("Nom"), "conj", 3, ""),
            (".", ".", "PUNCT", "", "punct", 4, ""),
        ]
        nlp, (s,) = make_parsed([rows])
        doc = nlp(s)
        assert [doc[i].text for i, _ in gen._blank_candidates(doc)] == ["timebat"]
        assert [doc[i].text for i, _ in gen._blank_candidates(doc, adverbs=True)] == ["Semper", "timebat"]
        for seed in range(5):
            random.seed(seed)
            assert gen.select_cloze_target(nlp, s) == 4

    def test_participles_and_enclitic_forms_have_no_cell(self):
        assert gen._cell("VERB", {"VerbForm": "Part", "Case": "Nom", "Number": "Sing"}) is None
        assert gen._cell("ADV", {}) is None
        assert gen._cell("VERB", {"VerbForm": "Inf", "Voice": "Act"}) == {"VerbForm": "Inf", "Voice": "Act"}
        rows = [("Tantaene", "tantaene", "ADJ", _n("Nom", "Fem", "Plur"), "amod", 1, ""),
                ("irae", "ira", "NOUN", _n("Nom", "Fem", "Plur"), "root", None, ""),
                ("bene", "bene", "ADV", "", "advmod", 1, "")]
        nlp, (s,) = make_parsed([rows])
        assert [e["text"] for e in gen.passage_pool(nlp, [s])] == ["irae"]

    def test_future_is_not_offered_against_future_perfect(self, no_lexicon):
        fut = "Mood=Ind|Number=Sing|Person=2|Tense=Fut|Voice=Act|VerbForm=Fin"
        rows = [[("consilia", "consilium", "NOUN", _n("Acc", "Neut", "Plur"), "obj", 1, ""),
                 ("capies", "capio", "VERB", fut, "root", None, "")]]
        rows += [[(form, lemma, "VERB", fut + extra, "root", None, "")] for form, lemma, extra in (
            ("egeris", "ago", "|Aspect=Perf"), ("uidebis", "uideo", ""), ("ages", "ago", ""),
            ("audies", "audio", ""), ("fueris", "sum", "|Aspect=Perf"))]
        nlp, sentences = make_parsed(rows)
        pool = gen.passage_pool(nlp, sentences)
        doc = nlp(sentences[0])
        assert sorted(gen._cell_distractors(doc, doc[1], pool)) == ["ages", "audies", "uidebis"]

    def test_capital_follows_the_answer(self, regia, no_lexicon):
        """A sentence-initial answer does not stand out among lower-case options."""
        nlp, sentences, pool = regia
        doc = nlp(sentences[3])                       # "Rex in insula puerum timebat ."
        options = gen._cell_distractors(doc, doc[0], pool + [
            {"text": "pater", "lemma": "pater", "pos": "NOUN", "feats": {"Case": "Nom", "Number": "Sing"}, "name": False},
            {"text": "miles", "lemma": "miles", "pos": "NOUN", "feats": {"Case": "Nom", "Number": "Sing"}, "name": False},
        ])
        assert len(options) == 3 and all(o[:1].isupper() for o in options)

    def test_lexicon_inflects_passage_lemmas_to_the_cell(self):
        pytest.importorskip("latincy_lexicon")
        rows = [
            [("rex", "rex", "NOUN", _n("Nom"), "nsubj", 2, ""),
             ("regem", "rex", "NOUN", _n("Acc"), "obj", 2, ""),
             ("timebat", "timeo", "VERB", _V3, "root", None, "")],
            [("puer", "puer", "NOUN", _n("Nom"), "nsubj", 1, ""), ("uenit", "uenio", "VERB", _V3, "root", None, "")],
            [("mater", "mater", "NOUN", _n("Nom", "Fem"), "nsubj", 1, ""), ("uenit", "uenio", "VERB", _V3, "root", None, "")],
            [("arca", "arca", "NOUN", _n("Nom", "Fem"), "nsubj", 1, ""), ("uenit", "uenio", "VERB", _V3, "root", None, "")],
        ]
        nlp, sentences = make_parsed(rows)
        doc = nlp(sentences[0])
        got = gen._cell_distractors(doc, doc[1], gen.passage_pool(nlp, sentences))
        assert sorted(got) == ["arcam", "matrem", "puerum"]

    def test_lexicon_is_not_trusted_with_a_form_it_does_not_regenerate(self):
        pytest.importorskip("latincy_lexicon")
        entry = {"text": "ui", "lemma": "uis", "pos": "NOUN", "feats": {"Case": "Abl", "Number": "Sing"}}
        assert gen._reinflected(entry, {"Case": "Acc", "Number": "Sing"}) is None

    def test_substrate_passage_carries_the_blank_types_without_lexicon(self, no_lexicon):
        """The model-free path with no latincy-lexicon still makes these types
        from a passage that has the forms (tests/conftest.py REGIA)."""
        bank = bank_from_substrate(
            parsed_machine(REGIA), types=["mc_cloze", "double_cloze", "who_is_who", "free_translation"],
            count_per_type=2, seed="r-1",
        )
        counts: dict[str, int] = {}
        for ex in bank["exercises"]:
            counts[ex["type"]] = counts.get(ex["type"], 0) + 1
        assert counts == {"cloze_mc": 2, "double_cloze": 2, "who_is_who": 2, "free_translation": 2}

    def test_dispatch_makes_cloze_on_the_substrate(self, no_lexicon):
        bank = bank_from_substrate(parsed_machine(REGIA), types=["mc_cloze"], count_per_type=3, seed="c-1")
        assert len(bank["exercises"]) == 3
        assert all(len(ex["display"]["options"]) == 4 for ex in bank["exercises"])


# -- E3. double_cloze: each blank its own lemma ---------------------------------


class TestDoubleCloze:
    def test_each_blank_is_offered_its_own_lemma_only(self, regia, no_lexicon):
        nlp, sentences, pool = regia
        ex = gen.make_double_cloze_exercise(nlp, sentences[3], passage_tokens=pool)   # Rex ... puerum
        shown = ex.present()
        assert ex._target_indices == (0, 3)
        assert set(shown["options_a"]) == {"Rex", "Regem", "Regis", "Regi"}
        assert set(shown["options_b"]) == {"puerum", "puer", "pueri"}
        assert not set(shown["options_a"]) & set(shown["options_b"])      # no swap can be right

    def test_three_options_per_blank_or_no_card(self, regia, no_lexicon):
        nlp, sentences, pool = regia
        # "Puer regi arcam dabat ." — arca has one other form in the passage.
        assert gen.make_double_cloze_exercise(nlp, sentences[4], passage_tokens=pool) is None
        assert gen.make_double_cloze_exercise(nlp, sentences[3]) is None        # no passage at all

    def test_no_pair_of_neighbors_or_of_head_and_dependent(self, no_lexicon):
        forms = [[(f, "mater", "NOUN", _n(c, "Fem"), "root", None, "")] for f, c in
                 (("mater", "Nom"), ("matrem", "Acc"), ("matre", "Abl"))]
        forms += [[(f, "rex", "NOUN", _n(c), "root", None, "")] for f, c in
                  (("rex", "Nom"), ("regem", "Acc"), ("rege", "Abl"))]
        neighbors = [("matris", "mater", "NOUN", _n("Gen", "Fem"), "nmod", 1, ""),
                     ("regi", "rex", "NOUN", _n("Dat"), "iobj", 2, ""),
                     ("dabat", "do", "VERB", _V3, "root", None, "")]
        linked = [("matris", "mater", "NOUN", _n("Gen", "Fem"), "nmod", 3, ""),
                  ("semper", "semper", "ADV", "", "advmod", 4, ""),
                  ("bonae", "bonus", "ADJ", _n("Gen", "Fem"), "amod", 0, ""),
                  ("regi", "rex", "NOUN", _n("Dat"), "iobj", 4, ""),
                  ("dabat", "do", "VERB", _V3, "root", None, "")]
        apart = [("matris", "mater", "NOUN", _n("Gen", "Fem"), "nmod", 4, ""),
                 ("semper", "semper", "ADV", "", "advmod", 3, ""),
                 ("regi", "rex", "NOUN", _n("Dat"), "iobj", 3, ""),
                 ("dabat", "do", "VERB", _V3, "root", None, ""),
                 ("donum", "donum", "NOUN", _n("Acc", "Neut"), "obj", 3, "")]
        nlp, sentences = make_parsed([neighbors, linked, apart, *forms])
        pool = gen.passage_pool(nlp, sentences)
        assert gen.make_double_cloze_exercise(nlp, sentences[0], passage_tokens=pool) is None
        assert gen.make_double_cloze_exercise(nlp, sentences[1], passage_tokens=pool) is None
        made = gen.make_double_cloze_exercise(nlp, sentences[2], passage_tokens=pool)
        assert made is not None and made._target_indices == (0, 2)

    def test_two_forms_of_one_lemma_are_not_paired(self, no_lexicon):
        """"puer ... puerum": both blanks would list the same forms, and the
        swapped answer could not be told from the right one."""
        rows = [[("puer", "puer", "NOUN", _n("Nom"), "nsubj", 3, ""),
                 ("semper", "semper", "ADV", "", "advmod", 3, ""),
                 ("puerum", "puer", "NOUN", _n("Acc"), "obj", 3, ""),
                 ("uidet", "uideo", "VERB", _V3, "root", None, "")],
                [("pueri", "puer", "NOUN", _n("Gen"), "root", None, "")],
                [("puero", "puer", "NOUN", _n("Dat"), "root", None, "")]]
        nlp, sentences = make_parsed(rows)
        pool = gen.passage_pool(nlp, sentences)
        assert gen.make_double_cloze_exercise(nlp, sentences[0], passage_tokens=pool) is None

    def test_after_in_the_other_of_accusative_and_ablative_is_not_offered(self, regia, no_lexicon):
        nlp, sentences, pool = regia
        doc = nlp(sentences[1])                       # "Danae puerum in arca servabat ."
        assert "arcam" not in gen._other_case_forms(doc, doc[3], pool)
        doc = nlp(sentences[4])                       # "Puer regi arcam dabat ." — no preposition
        assert gen._other_case_forms(doc, doc[2], pool) == ["arca"]

    def test_lexicon_fills_the_cases_and_drops_syncretic_spellings(self):
        pytest.importorskip("latincy_lexicon")
        rows = [("uenit", "uenio", "VERB", _V3, "root", None, ""),
                ("in", "in", "ADP", "", "case", 2, ""),
                ("senatum", "senatus", "NOUN", _n("Acc"), "obl", 0, "")]
        nlp, (s,) = make_parsed([rows])
        doc = nlp(s)
        options = gen._other_case_forms(doc, doc[2], [])
        assert options and "senatu" not in options          # ablative after "in"
        assert "senatus" not in options                     # also the accusative plural


# -- E8. who_is_who: one option per name ----------------------------------------


def _person(form: str, lemma: str, case: str, dep: str, head: int | None, ent: str = "PERSON", pos: str = "PROPN"):
    return (form, lemma, pos, _n(case), dep, head, ent)


class TestWhoIsWho:
    def test_no_other_form_of_the_answer_and_one_form_per_name(self, no_lexicon):
        rows = [
            [("senatus", "senatus", "NOUN", _n("Nom"), "nsubj", 2, ""),
             _person("Catilinam", "Catilina", "Acc", "obj", 2),
             ("timebat", "timeo", "VERB", _V3, "root", None, "")],
            [("abi", "abeo", "VERB", "Mood=Imp|Number=Sing|Person=2", "root", None, ""),
             _person("Catilina", "Catilina", "Voc", "vocative", 0)],
            [("consul", "consul", "NOUN", _n("Nom"), "nsubj", 2, ""),
             _person("Gracchum", "Gracchus", "Acc", "obj", 2),
             ("occidit", "occido", "VERB", _V3, "root", None, "")],
            [("consul", "consul", "NOUN", _n("Nom"), "nsubj", 2, ""),
             _person("Gracchi", "gracchus", "Gen", "nmod", 0),
             ("uenit", "uenio", "VERB", _V3, "root", None, "")],
            [("rex", "rex", "NOUN", _n("Nom"), "nsubj", 2, ""),
             _person("Polydectis", "polydectus", "Gen", "nmod", 0),
             ("uenit", "uenio", "VERB", _V3, "root", None, "")],
            [("rex", "rex", "NOUN", _n("Nom"), "nsubj", 2, ""),
             _person("Polydectes", "Polydectes", "Nom", "appos", 0),
             ("uenit", "uenio", "VERB", _V3, "root", None, "")],
        ]
        nlp, sentences = make_parsed(rows)
        pool = gen._entities_in([nlp(s) for s in sentences])
        for seed in range(6):
            random.seed(seed)
            ex = gen.make_who_is_who_exercise(nlp, sentences[0], entity_pool=pool)
            options = ex.present()["options"]
            assert ex.target == "Catilinam" and "Catilina" not in options
            assert len(options) == 3
            # Gracchum / Gracchi and Polydectis / Polydectes are one name each,
            # whatever lemma the model gave them.
            assert len({o[:6] for o in options}) == 3

    def test_fewer_than_two_other_names_is_no_card(self):
        nlp, sentences, _, _ = read_machine(make_machine(extra_sentence=True))
        pool = gen._entities_in([nlp(s) for s in sentences])        # Romani, Galli, Romanos: two peoples
        assert all(gen.make_who_is_who_exercise(nlp, s, entity_pool=pool) is None for s in sentences)

    def test_name_twice_in_the_sentence_is_not_gapped(self, regia):
        nlp, sentences, _ = regia
        rows = [_person("Perseus", "Perseus", "Nom", "nsubj", 2),
                _person("Persei", "perseus", "Gen", "nmod", 3),
                ("matrem", "mater", "NOUN", _n("Acc", "Fem"), "obj", 3, ""),
                ("amabat", "amo", "VERB", _V3, "root", None, "")]
        nlp2, (s,) = make_parsed([rows])
        pool = gen._entities_in([nlp(x) for x in sentences])
        assert gen.make_who_is_who_exercise(nlp2, s, entity_pool=pool) is None

    def test_non_names_from_ner_are_dropped(self):
        rows = [
            # sentence-initial common words NER took for names
            [("Comprehendit", "comprehendo", "VERB", _V3, "root", None, "PERSON"),
             _person("Perseum", "Perseus", "Acc", "obj", 0)],
            [("Urbs", "urbs", "NOUN", _n("Nom", "Fem"), "nsubj", 1, "LOC"),
             ("fuit", "sum", "AUX", _V3, "root", None, "")],
            # an ethnic adjective mid-sentence
            [("uidit", "uideo", "VERB", _V3, "root", None, ""),
             ("Tyrias", "tyrius", "ADJ", _n("Acc", "Fem", "Plur"), "amod", 2, "LOC"),
             ("arces", "arx", "NOUN", _n("Acc", "Fem", "Plur"), "obj", 0, "")],
            # a bare initial is no name; an initial with its name is
            [("uidit", "uideo", "VERB", _V3, "root", None, ""),
             ("C.", "Gaius", "PROPN", "", "obj", 0, "PERSON")],
        ]
        nlp, sentences = make_parsed(rows)
        assert [e["text"] for e in gen._entities_in([nlp(s) for s in sentences])] == ["Perseum"]

    def test_initial_with_name_is_kept(self):
        machine = parsed_machine([[("uidit", "uideo", "VERB", _V3, "root", None, ""),
                                   ("P.", "Publius", "PROPN", "", "obj", 0, ""),
                                   ("Scipio", "Scipio", "PROPN", _n("Nom"), "flat", 1, "")]])
        machine["annotations"].append({"target": "t0001", "layer": "entity", "body": "PERSON",
                                       "span": ["t0001", "t0002"]})
        nlp, sentences, _, _ = read_machine(machine)
        assert [e["text"] for e in gen.passage_entities(nlp, sentences[0])] == ["P. Scipio"]

    def test_dispatch_makes_cards_on_the_substrate(self):
        bank = bank_from_substrate(parsed_machine(REGIA), types=["who_is_who"], count_per_type=3, seed="w-1")
        assert len(bank["exercises"]) == 3
        for ex in bank["exercises"]:
            assert set(ex["display"]["options"]) <= {"Acrisius", "Danae", "Iuppiter", "Perseus"}


# -- E9. semantic_pair: sound pairs, same-cell options ---------------------------


class Collocations:
    """Stands in for VocabularyData: symmetric PPMI pairs, no frequencies."""

    glosses: dict = {}

    def __init__(self, pairs: dict[tuple[str, str], float]) -> None:
        self._by: dict[str, list[tuple[str, float]]] = {}
        for (a, b), score in pairs.items():
            self._by.setdefault(a, []).append((b, score))
            self._by.setdefault(b, []).append((a, score))

    def get_collocates(self, word: str, n: int = 10) -> list[tuple[str, float]]:
        return sorted(self._by.get(word, []), key=lambda x: -x[1])[:n]

    def get_rank(self, word: str) -> None:
        return None


_ABL = _n("Abl", "Fem")
PAIR_PASSAGE = [
    # 0 "quid superiore nocte egisti ?"
    [("quid", "quis", "PRON", "", "obj", 3, ""),
     ("superiore", "superior", "ADJ", _ABL, "amod", 2, ""),
     ("nocte", "nox", "NOUN", _ABL, "obl", 3, ""),
     ("egisti", "ago", "VERB", "Mood=Ind|Number=Sing|Person=2|Tense=Past|VerbForm=Fin", "root", None, ""),
     ("?", "?", "PUNCT", "", "punct", 3, "")],
    # 1 "matrem et puerum excepit ." — coordinated, not a phrase
    [("matrem", "mater", "NOUN", _n("Acc", "Fem"), "obj", 3, ""),
     ("et", "et", "CCONJ", "", "cc", 2, ""),
     ("puerum", "puer", "NOUN", _n("Acc"), "conj", 0, ""),
     ("excepit", "excipio", "VERB", _V3, "root", None, "")],
] + [[(adj, lemma, "ADJ", _ABL, "amod", 1, ""), (noun, nlemma, "NOUN", _ABL, "root", None, "")]
     for adj, lemma, noun, nlemma in (
         ("publica", "publicus", "re", "res"), ("magna", "magnus", "caede", "caedes"),
         ("acerba", "acerbus", "uirtute", "uirtus"), ("longa", "longus", "uia", "uia"),
         ("tuta", "tutus", "patientia", "patientia"))]


class TestSemanticPair:
    PPMI = {("superiore", "nocte"): 4.0, ("matrem", "puerum"): 5.1, ("publica", "re"): 7.6,
            ("quid", "egisti"): 9.0}

    def test_pair_is_a_phrase_and_options_share_the_cell(self, no_lexicon):
        nlp, sentences = make_parsed(PAIR_PASSAGE)
        vocab = Collocations(self.PPMI)
        pool = gen.passage_pool(nlp, sentences)
        assert gen.select_collocation_pair(nlp, sentences[0], vocab)[:2] == (1, 2)
        for seed in range(6):
            random.seed(seed)
            ex = gen.make_semantic_pair_exercise(nlp, sentences[0], vocab, passage_tokens=pool)
            shown = ex.present()
            assert (ex._target_a, ex._target_b) == ("superiore", "nocte")
            assert len(shown["options_a"]) == 4 and len(shown["options_b"]) == 4
            assert set(shown["options_a"]) <= {"superiore", "publica", "magna", "acerba", "longa", "tuta"}
            assert set(shown["options_b"]) <= {"nocte", "re", "caede", "uirtute", "uia", "patientia"}
            # "publica re" is a pair of its own: the two are never both on offer.
            assert not {"publica", "re"} <= set(shown["options_a"]) | set(shown["options_b"])

    def test_coordinated_words_are_no_pair(self):
        nlp, sentences = make_parsed(PAIR_PASSAGE)
        assert gen.select_collocation_pair(nlp, sentences[1], Collocations(self.PPMI)) is None

    def test_no_parse_no_pair(self):
        nlp, sentences, _, _ = read_machine(make_machine())          # no syntax layer
        vocab = Collocations({("bella", "magna"): 9.0, ("rebus", "adversis"): 9.0})
        assert all(gen.select_collocation_pair(nlp, s, vocab) is None for s in sentences)

    def test_names_repeats_disagreement_and_long_sentences_are_out(self):
        base = [("bella", "bellum", "NOUN", _n("Acc", "Neut", "Plur"), "obj", 2, ""),
                ("magna", "magnus", "ADJ", _n("Acc", "Neut", "Plur"), "amod", 0, ""),
                ("gerebant", "gero", "VERB", _V3, "root", None, "")]
        vocab = Collocations({("bella", "magna"): 9.0, ("Bella", "magna"): 9.0})

        def pair(rows):
            nlp, (s,) = make_parsed([rows])
            return gen.select_collocation_pair(nlp, s, vocab)

        assert pair(base) is not None
        assert pair([("Bella", *base[0][1:]), *base[1:]]) is None                       # capitalized
        assert pair([base[0], (base[1][0], "magnus", "ADJ", _n("Abl", "Fem"), "amod", 0, ""), base[2]]) is None
        assert pair([*base, ("bella", "bellum", "NOUN", _n("Acc", "Neut", "Plur"), "conj", 0, "")]) is None
        filler = [("et", "et", "CCONJ", "", "cc", 2, "")] * 24
        assert pair([*base, *filler]) is None                                             # over 25 words

    def test_three_options_per_blank_or_no_card(self, no_lexicon):
        nlp, sentences = make_parsed(PAIR_PASSAGE[:3])           # too few words in the cell
        pool = gen.passage_pool(nlp, sentences)
        assert gen.make_semantic_pair_exercise(nlp, sentences[0], Collocations(self.PPMI), passage_tokens=pool) is None


# -- E7. odd_one_out: nouns, no names --------------------------------------------


class TestOddOneOut:
    VECS = {"rex": [1.0, 0.1, 0.0], "regina": [0.9, 0.2, 0.0], "imperator": [0.8, 0.0, 0.1], "aqua": [0.0, 0.1, 1.0],
            "narro": [1.0, 0.0, 0.0], "dico": [0.9, 0.1, 0.0], "loquor": [0.8, 0.1, 0.1], "curro": [0.0, 0.0, 1.0]}

    def _nlp(self):
        from unittest.mock import MagicMock

        nlp = MagicMock()
        nlp.vocab.get_vector.side_effect = lambda w: self.VECS.get(w, [0.0, 0.0, 0.0])
        return nlp

    def test_only_nouns_are_grouped(self):
        forms = {"narro": ["narrat"], "dico": ["dicit"], "loquor": ["loquitur"], "curro": ["currit"]}
        pos = {lemma: "VERB" for lemma in forms}
        assert gen.make_odd_one_out_exercise(nlp=self._nlp(), forms_by_lemma=forms, pos_by_lemma=pos) is None
        forms.update({"rex": ["regem"], "regina": ["reginam"], "imperator": ["imperatoris"], "aqua": ["aquam"]})
        pos.update({lemma: "NOUN" for lemma in ("rex", "regina", "imperator", "aqua")})
        for seed in range(8):
            random.seed(seed)
            ex = gen.make_odd_one_out_exercise(nlp=self._nlp(), forms_by_lemma=forms, pos_by_lemma=pos)
            assert set(ex.present()["options"]) == {"regem", "reginam", "imperatoris", "aquam"}

    def test_capitalized_forms_are_left_out(self):
        forms = {"rex": ["Rex", "regem"], "regina": ["Regina"], "imperator": ["imperatoris"], "aqua": ["aquam"]}
        pos = {lemma: "NOUN" for lemma in forms}
        assert gen.make_odd_one_out_exercise(nlp=self._nlp(), forms_by_lemma=forms, pos_by_lemma=pos) is None
        forms["regina"].append("reginam")
        ex = gen.make_odd_one_out_exercise(nlp=self._nlp(), forms_by_lemma=forms, pos_by_lemma=pos)
        assert set(ex.present()["options"]) == {"regem", "reginam", "imperatoris", "aquam"}
        assert forms["rex"] == ["Rex", "regem"]                # the caller's pool is not edited


# -- E5 / E6. glosses ------------------------------------------------------------


class GlossToken:
    """A spaCy-like token carrying latincy-lexicon's ``_.gloss``."""

    def __init__(self, text, lemma, pos, gloss="", feats=None, ent=False, start=False):
        self.text, self.lemma_, self.pos_ = text, lemma, pos
        self._ = type("Underscore", (), {"gloss": gloss})()
        self.morph = type("Morph", (), {"to_dict": staticmethod(lambda f=dict(feats or {}): dict(f))})()
        self.ent_iob_, self.ent_type_ = ("B", "LOC") if ent else ("O", "")
        self.is_sent_start = start

    @staticmethod
    def has_extension(name: str) -> bool:
        return name == "gloss"


class TestGlosses:
    @pytest.fixture(autouse=True)
    def _token_gloss_only(self, monkeypatch):
        """These tests set ``_.gloss`` on made-up tokens: the lexicon's own entry for the lemma stays out."""
        monkeypatch.setattr(gen._lx, "gloss", lambda lemma, upos, attested=None: "")

    def test_short_gloss_keeps_whole_senses(self):
        assert gen._short_gloss("wish, want, prefer, hope, desire") == "wish, want, prefer"
        assert gen._short_gloss("he/she/it; that") == "he/she/it, that"          # "/" stays in its sense
        long = "Sequani, tribe in E. Gaul - in Caesar's Gallic War, allies of the Germans"
        assert gen._short_gloss(long) == "Sequani"                               # no cut mid-word
        # a sense a comma cut out of its parenthesis is not shown in half
        assert gen._short_gloss("Aquitania, a division of Gaul (southwest, coastal)") == "Aquitania"
        assert gen._short_gloss("a very long single sense that runs well past the limit of characters allowed") == \
            "a very long single sense that runs well past the"

    def test_match_pairs_share_no_sense_word(self):
        glosses = {"oris": "shore, coast", "litora": "shore, beach", "regem": "king", "rex": "king",
                   "puerum": "boy", "matrem": "mother", "arcam": "chest"}
        for seed in range(20):
            random.seed(seed)
            picked, _ = gen._select_vocab_pairs(4, glosses=glosses)
            assert not {"oris", "litora"} <= set(picked) and not {"regem", "rex"} <= set(picked)
        assert gen._distinct_gloss_pairs([("oris", "shore"), ("litora", "shore")], 2) is None

    def test_passage_glosses_skips_what_the_dictionary_misreads(self):
        tokens = [
            GlossToken("Gallos", "gallus", "NOUN", "cock, rooster", start=True),      # sentence-initial: kept
            GlossToken("a", "ab", "ADP"),
            GlossToken("Belgis", "Belgae", "PROPN", "Belgae"),
            GlossToken("Matrona", "matrona", "NOUN", "wife", ent=True),               # the river Marne
            GlossToken("diuidit", "diuido", "VERB", "divide/separate, break up"),
            GlossToken("minime", "parum", "ADV", "too little", feats={"Degree": "Sup"}),
            GlossToken("maximus", "magnus", "ADJ", "large, great"),                   # Degree not tagged
            GlossToken("fortissimi", "fortis", "ADJ", "strong, brave", feats={"Degree": "Sup"}),
            GlossToken("tantaene", "tantaene", "ADJ", "of such size"),
            GlossToken("bene", "bene", "ADV", "well"),
        ]
        out = gen.passage_glosses(lambda text: tokens, "x")
        assert out == {"gallos": "cock, rooster", "diuidit": "divide/separate, break up",
                       "fortissimi": "strong, brave", "bene": "well"}

    def test_lemma_entry_comes_before_the_form_gloss(self, monkeypatch):
        iam = GlossToken("iam", "iam", "ADV", "go, walk")              # the pipe glossed the form as *eo*
        assert gen._token_gloss(iam) == "go, walk"
        monkeypatch.setattr(gen._lx, "gloss", lambda lemma, upos, attested=None:
                            "now, already" if (lemma, upos, attested) == ("iam", "ADV", "iam") else "")
        assert gen._token_gloss(iam) == "now, already"
        assert gen._token_gloss(GlossToken("urbem", "urbs", "NOUN", "city")) == "city"   # no entry: the pipe's
        assert gen.passage_glosses(lambda text: [iam], "x") == {"iam": "now, already"}
        bare = type("T", (), {"text": "iam", "lemma_": "iam", "pos_": "ADV",
                              "has_extension": staticmethod(lambda name: False)})()
        assert gen._token_gloss(bare) == ""                            # no gloss layer on the doc: none

    def test_words_gloss_only_where_the_lexicon_has_none(self, words):
        furor = GlossToken("furor", "furor", "NOUN", "madness, rage")
        assert gen._cue_gloss(furor, words, None) == "madness, rage"
        assert gen._cue_gloss(GlossToken("furor", "furor", "NOUN"), words, None) == "frenzy, fury"

    def test_a_callers_gloss_map_is_taken_as_given(self, monkeypatch):
        """A caller's own map decides the gloss; one read off the passage is keyed
        by form, so the token's own gloss comes before its entry."""
        furor = GlossToken("furor", "furor", "NOUN", "madness, rage")
        assert gen._cue_gloss(furor, None, {"furor": "frenzy"}) == "frenzy"
        from_passage = gen.PassageGlosses({"furor": "steal"})             # the verb came first
        assert gen._cue_gloss(furor, None, from_passage) == "madness, rage"
        assert gen._cue_gloss(GlossToken("furor", "furor", "NOUN"), None, from_passage) == "steal"
        assert isinstance(gen.passage_glosses(lambda text: [furor], "x"), gen.PassageGlosses)

        rows = [("furor", "furor", "NOUN", _n("Nom"), "nsubj", 1, ""),
                ("crescit", "cresco", "VERB", _V3, "root", None, "")]
        nlp, (s,) = make_parsed([rows])
        monkeypatch.setattr(gen, "_token_gloss", lambda t: "madness, rage" if t.pos_ == "NOUN" else "")
        ex = gen.make_translation_exercise(nlp, s, passage_glosses=from_passage)
        assert ex is not None and ex._glosses == ["madness", "rage"]
        ex = gen.make_translation_exercise(nlp, s, passage_glosses={"furor": "frenzy"})
        assert ex is not None and ex._glosses == ["frenzy"]

    def test_translation_reaches_words_the_passage_map_left_out(self, monkeypatch):
        """The passage map keeps a sample (``max_pairs``); ``free_translation`` still
        glosses a word the map would have taken. A caller's own map stays as given."""
        rows = [("furor", "furor", "NOUN", _n("Nom"), "nsubj", 1, ""),
                ("crescit", "cresco", "VERB", _V3, "root", None, "")]
        nlp, (s,) = make_parsed([rows])
        monkeypatch.setattr(gen, "_token_gloss", lambda t: "madness, rage" if t.pos_ == "NOUN" else "")
        sampled = gen.PassageGlosses({"urbem": "city"})                    # furor not in the sample
        ex = gen.make_translation_exercise(nlp, s, passage_glosses=sampled)
        assert ex is not None and ex._glosses == ["madness", "rage"]
        assert gen.make_translation_exercise(nlp, s, passage_glosses={"urbem": "city"}) is None

    def test_pairs_are_spread_over_the_passage(self):
        tokens = [GlossToken(f"uerbum{chr(97 + i // 26)}{chr(97 + i % 26)}", "uerbum", "NOUN", f"word {i}")
                  for i in range(96)]
        out = gen.passage_glosses(lambda text: tokens, "x", max_pairs=24)
        assert len(out) == 24 and list(out.values())[-1] == "word 92"          # not the first 24

    @pytest.fixture
    def words(self, tmp_path):
        records = [
            {"lemma": "furor", "pos": "verb", "glosses": ["to steal, plunder"]},
            {"lemma": "furor", "pos": "noun", "glosses": ["frenzy, fury, rage"]},
            {"lemma": "invidia", "pos": "noun", "glosses": ["envy, grudge", "odium (the state of being hated by many people at once, in public life)"]},
            {"lemma": "minime", "pos": "adv", "glosses": ["superlative degree of parum; least of all", "not at all"]},
            {"lemma": "consili", "pos": "noun", "glosses": ["inflection of consilium", "alternative form of consilii"]},
            {"lemma": "animal", "pos": "noun", "glosses": ["animal", "living creature"]},
            {"lemma": "vero", "pos": "adv", "glosses": ["used to affirm", "truly"]},
        ]
        (tmp_path / "latin-glosses.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        return VocabularyData(words_dir=tmp_path)

    def test_glosses_by_part_of_speech_and_spelling(self, words):
        assert words.get_glosses("furor") == ["to steal, plunder"]              # first record, as before
        assert words.get_glosses("furor", pos="noun") == ["frenzy, fury, rage"]
        assert words.get_glosses("furor", pos="adj") == []
        assert words.get_glosses("inuidia", pos="noun")[0] == "envy, grudge"    # u for v
        assert words.get_glosses("nemo") == [] and words.get_glosses("nemo", pos="noun") == []

    def test_word_glosses_are_fit_to_show(self, words):
        def tok(text, lemma, pos):
            return GlossToken(text, lemma, pos)

        assert gen._word_glosses(words, tok("furor", "furor", "NOUN")) == ["frenzy, fury, rage"]
        assert gen._word_glosses(words, tok("inuidia", "inuidia", "NOUN")) == ["envy, grudge", "odium"]
        assert gen._word_glosses(words, tok("minime", "minime", "ADV")) == ["not at all"]
        assert gen._word_glosses(words, tok("consili", "consili", "NOUN")) == []
        assert gen._word_glosses(words, tok("animal", "animal", "NOUN")) == ["living creature"]
        assert gen._word_glosses(words, tok("uero", "uero", "ADV")) == ["truly"]
        assert all(len(" / ".join(gen._word_glosses(words, tok(l, l, p)))) <= 60
                   for l, p in (("furor", "NOUN"), ("inuidia", "NOUN")))

    def test_translation_takes_the_gloss_of_the_tokens_own_part_of_speech(self, words):
        rows = [("furor", "furor", "NOUN", _n("Nom"), "nsubj", 1, ""),
                ("crescit", "cresco", "VERB", _V3, "root", None, "")]
        nlp, (s,) = make_parsed([rows])
        ex = gen.make_translation_exercise(nlp, s, words)
        assert ex is not None and ex._glosses == ["frenzy, fury, rage"]

    def test_translation_leaves_forms_a_gloss_cannot_name(self):
        """A lemma-level gloss cannot ask for a perfect infinitive or a
        participle, nor does "great" gloss *maximi*; a list heading
        ("especially:") is no gloss."""
        rows = [("potuisse", "possum", "VERB", "Aspect=Perf|VerbForm=Inf|Voice=Act", "xcomp", 3, ""),
                ("maximi", "magnus", "ADJ", _n("Gen") + "|Degree=Sup", "amod", 2, ""),
                ("dei", "deus", "NOUN", _n("Gen"), "nmod", 3, ""),
                ("uidetur", "uideor", "VERB", _V3, "root", None, "")]
        nlp, (s,) = make_parsed([rows])
        glosses = {"potuisse": "be able", "maximi": "great, large", "dei": "god", "uidetur": "seem"}
        for seed in range(8):
            random.seed(seed)
            ex = gen.make_translation_exercise(nlp, s, passage_glosses=glosses)
            assert ex._target_word in ("dei", "uidetur")
        assert gen._CROSS_REFERENCE.search("especially:") and not gen._CROSS_REFERENCE.search("a city: Rome")

    def test_translation_shows_the_form_wanted_and_never_gaps_a_name(self):
        nlp, sentences = make_parsed(REGIA)
        glosses = {"regem": "king", "Acrisius": "Acrisius", "timebat": "fear"}
        for seed in range(6):
            random.seed(seed)
            ex = gen.make_translation_exercise(nlp, sentences[0], passage_glosses=glosses)
            card = serialize_exercise(ex, "t")
            assert card["correct_answer"] in ("regem", "timebat")
            want = {"regem": {"Case": "Acc", "Number": "Sing"},
                    "timebat": {"Person": "3", "Number": "Sing", "Tense": "Imp", "Mood": "Ind", "Voice": "Act"}}
            assert card["display"]["features"] == want[card["correct_answer"]]
            assert set(card["display"]) == {"sentence", "glosses", "instruction", "features"}


# -- E4. morph_parse: tags that cannot be the key ---------------------------------


class TestParseIsSound:
    def _tok(self, rows, i):
        nlp, (s,) = make_parsed([rows])
        return nlp(s)[i]

    def test_subject_of_a_finite_verb_is_nominative(self):
        rows = [("uigiliae", "uigilia", "NOUN", _n("Gen", "Fem"), "nsubj", 1, ""),
                ("mouerunt", "moueo", "VERB", _V3, "root", None, "")]
        assert not gen._parse_is_sound(self._tok(rows, 0))
        rows[0] = ("uigiliae", "uigilia", "NOUN", _n("Nom", "Fem", "Plur"), "nsubj", 1, "")
        assert gen._parse_is_sound(self._tok(rows, 0))

    def test_accusative_subject_of_an_infinitive_is_fine(self):
        rows = [("Hannibalem", "Hannibal", "PROPN", _n("Acc"), "nsubj", 1, "PERSON"),
                ("praestitisse", "praesto", "VERB", "VerbForm=Inf|Voice=Act", "root", None, "")]
        assert gen._parse_is_sound(self._tok(rows, 0))

    def test_adjective_agrees_with_its_noun(self):
        rows = [("caelestibus", "caelestis", "ADJ", _n("Abl", "Masc", "Plur"), "amod", 1, ""),
                ("irae", "ira", "NOUN", _n("Nom", "Fem", "Plur"), "root", None, "")]
        assert not gen._parse_is_sound(self._tok(rows, 0))
        rows[0] = ("magnae", "magnus", "ADJ", _n("Nom", "Fem", "Plur"), "amod", 1, "")
        assert gen._parse_is_sound(self._tok(rows, 0))

    def test_bare_accusative_noun_modifier(self):
        rows = [("regina", "regina", "NOUN", _n("Nom", "Fem"), "root", None, ""),
                ("deum", "deus", "NOUN", _n("Acc"), "nmod", 0, "")]
        assert not gen._parse_is_sound(self._tok(rows, 1))
        rows[1] = ("deorum", "deus", "NOUN", _n("Gen", number="Plur"), "nmod", 0, "")
        assert gen._parse_is_sound(self._tok(rows, 1))

    def test_no_syntax_no_lexicon_everything_passes(self, no_lexicon):
        nlp, sentences, _, _ = read_machine(make_machine())
        assert all(gen._parse_is_sound(t) for s in sentences for t in nlp(s))

    def test_lexicon_denies_a_gender_and_a_two_reading_verb(self):
        pytest.importorskip("latincy_lexicon")
        nlp, (s,) = make_parsed([[
            ("poetis", "poeta", "NOUN", _n("Abl", "Fem", "Plur"), "obl", 3, ""),
            ("poetis", "poeta", "NOUN", _n("Abl", "Masc", "Plur"), "obl", 3, ""),
            ("conuocaueris", "conuoco", "VERB",
             "Aspect=Perf|Mood=Sub|Number=Sing|Person=2|Tense=Past|VerbForm=Fin|Voice=Act", "advcl", 3, ""),
            ("timebat", "timeo", "VERB", _V3, "root", None, ""),
        ]])
        doc = nlp(s)
        assert [gen._parse_is_sound(t) for t in doc] == [False, True, False, True]

    def test_sentence_the_parser_gave_up_on_is_not_keyed(self, regia, no_lexicon):
        """``orphan``: "regina deum tot uoluere casus" came back with *regina*
        vocative and *deum* accusative singular."""
        nlp, sentences, pool = regia
        rows = [tuple(r[:7]) for r in REGIA[3]]                 # Rex in insula puerum timebat .
        rows[2] = (*rows[2][:4], "orphan", 4, "")
        nlp2, (s,) = make_parsed([rows])
        assert gen.make_double_cloze_exercise(nlp, sentences[3], passage_tokens=pool) is not None
        assert gen.make_double_cloze_exercise(nlp2, s, passage_tokens=pool) is None
        assert gen.make_morph_parse_exercise(nlp, sentences[3]) is not None
        assert gen.make_morph_parse_exercise(nlp2, s) is None

    def test_factory_passes_over_an_unsound_target(self):
        rows = [("uigiliae", "uigilia", "NOUN", _n("Gen", "Fem"), "nsubj", 1, ""),
                ("mouerunt", "moueo", "VERB", "VerbForm=Part", "root", None, "")]
        rows[1] = ("mouerunt", "moueo", "VERB", _V3, "root", None, "")
        nlp, (s,) = make_parsed([rows])
        for seed in range(6):
            random.seed(seed)
            ex = gen.make_morph_parse_exercise(nlp, s)
            assert ex is not None and ex._form == "mouerunt"
