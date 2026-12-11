"""Double cloze — two blanks in grammatical contrast (Case), morph layer only."""
from __future__ import annotations
import re

import pytest

from latincy_learn.bank import serialize_exercise, serialize_exercises
from latincy_learn.base import ErrorType
from latincy_learn.data.substrate import bank_from_substrate, read_machine
from latincy_learn.exercises.double_cloze import DoubleClozeExercise
from latincy_learn.generation import (
    ALL_TYPES,
    generate_exercises_from_sentences,
    make_double_cloze_exercise,
    passage_forms_by_lemma,
    passage_pool,
)
from tests.conftest import REGIA, make_mock_doc, make_mock_nlp, make_mock_token, parsed_machine
from tests.test_substrate import make_machine


def _noun(text: str, lemma: str, case: str, i: int):
    return make_mock_token(text, lemma=lemma, pos="NOUN", i=i,
                           morph_features={"Case": case, "Number": "Sing"})


# "puer puerum videt" — two forms of one lemma, side by side.
PUER = [
    _noun("puer", "puer", "Nom", 0),
    _noun("puerum", "puer", "Acc", 1),
    make_mock_token("videt", lemma="video", pos="VERB", i=2,
                    morph_features={"Tense": "Pres", "Person": "3"}),
]
PUER_SENT = "puer puerum videt"

# "rex semper puerum videt" — two lemmas, two cases, a word between them.
REX = [
    _noun("rex", "rex", "Nom", 0),
    make_mock_token("semper", lemma="semper", pos="ADV", i=1, morph_features={}),
    _noun("puerum", "puer", "Acc", 2),
    make_mock_token("videt", lemma="video", pos="VERB", i=3,
                    morph_features={"Tense": "Pres", "Person": "3"}),
]
REX_SENT = "rex semper puerum videt"

# The rest of the "passage": the other case forms of both lemmas.
FORMS = [
    _noun("regem", "rex", "Acc", 0),
    _noun("regis", "rex", "Gen", 1),
    _noun("puer", "puer", "Nom", 2),
    _noun("pueri", "puer", "Gen", 3),
]
FORMS_SENT = "regem regis puer pueri"

REX_FORMS = {"rex", "regem", "regis", "regi", "rege"}
PUER_FORMS = {"puer", "puerum", "pueri", "puero", "puere"}

# Only one case-bearing token: no contrast possible.
SOLO = [
    _noun("puer", "puer", "Nom", 0),
    make_mock_token("currit", lemma="curro", pos="VERB", i=1,
                    morph_features={"Tense": "Pres"}),
]
SOLO_SENT = "puer currit"

# Two nouns, same case: no contrast possible either.
SAME = [
    _noun("puer", "puer", "Nom", 0),
    make_mock_token("semper", lemma="semper", pos="ADV", i=1, morph_features={}),
    _noun("amicus", "amicus", "Nom", 2),
]
SAME_SENT = "puer semper amicus"


@pytest.fixture
def nlp():
    return make_mock_nlp({PUER_SENT: PUER, REX_SENT: REX, FORMS_SENT: FORMS,
                          SOLO_SENT: SOLO, SAME_SENT: SAME})


@pytest.fixture
def pool(nlp):
    return passage_pool(nlp, [REX_SENT, FORMS_SENT])


class TestExercise:
    def test_present_blanks_both_targets(self, nlp):
        ex = DoubleClozeExercise(nlp=nlp)
        ex.prepare(sentence=PUER_SENT, target_indices=(0, 1),
                   options_a=["puer", "puerum"], options_b=["puer", "puerum"],
                   contrast_feature="Case")
        p = ex.present()
        assert p["type"] == "double_cloze"
        assert p["sentence"] == "___A___ ___B___ videt"
        assert p["contrast_feature"] == "Case"

    def test_evaluate_pipe_answer(self, nlp):
        ex = DoubleClozeExercise(nlp=nlp)
        ex.prepare(sentence=PUER_SENT, target_indices=(0, 1), contrast_feature="Case")
        assert ex.evaluate("puer|puerum").correct
        bad = ex.evaluate("puerum|puer")
        assert not bad.correct
        assert bad.error_type == ErrorType.WRONG_CASE
        assert bad.detail == {"correct_a": False, "correct_b": False, "contrast_feature": "Case"}


class TestFactory:
    def test_picks_two_different_cases(self, nlp, pool):
        ex = make_double_cloze_exercise(nlp, REX_SENT, passage_tokens=pool)
        assert ex is not None
        assert ex._target_indices == (0, 2)
        assert ex._contrast_feature == "Case"
        p = ex.present()
        # Each blank is offered forms of its own lemma: the answers cannot be
        # swapped (one shared list made a swapped pair look wrong when it
        # was right).
        assert {"rex", "regem", "regis"} <= set(p["options_a"]) <= REX_FORMS
        assert {"puerum", "puer", "pueri"} <= set(p["options_b"]) <= PUER_FORMS
        assert not set(p["options_a"]) & set(p["options_b"])

    def test_none_without_two_case_tokens(self, nlp, pool):
        assert make_double_cloze_exercise(nlp, SOLO_SENT, passage_tokens=pool) is None

    def test_none_when_all_same_case(self, nlp, pool):
        assert make_double_cloze_exercise(nlp, SAME_SENT, passage_tokens=pool) is None

    def test_none_for_two_forms_of_one_lemma(self, nlp, pool):
        """"puer puerum videt": adjacent, and both blanks would list the same
        forms, so either order would have to be right."""
        assert make_double_cloze_exercise(nlp, PUER_SENT, passage_tokens=pool) is None

    def test_at_least_three_options_per_blank(self, nlp, pool, monkeypatch):
        from latincy_learn.data import lexicon

        monkeypatch.setattr(lexicon, "available", lambda: False)   # passage forms only
        ex = make_double_cloze_exercise(nlp, REX_SENT, passage_tokens=pool)
        p = ex.present()
        assert sorted(p["options_a"]) == ["regem", "regis", "rex"]
        assert sorted(p["options_b"]) == ["puer", "pueri", "puerum"]
        # Without the forms of puer in the passage its blank has too few options.
        thin = [e for e in pool if e["lemma"] != "puer"]
        assert make_double_cloze_exercise(nlp, REX_SENT, passage_tokens=thin) is None
        assert make_double_cloze_exercise(nlp, REX_SENT) is None

    def test_passage_forms_by_lemma(self):
        doc_tokens = PUER + [make_mock_token("pueri", lemma="puer", pos="NOUN", i=3,
                                            morph_features={"Case": "Gen"})]
        nlp = make_mock_nlp({"x y": doc_tokens})
        pool = passage_forms_by_lemma(nlp, "x y")
        assert pool["puer"] == ["puer", "puerum", "pueri"]
        # Content words without Case are pooled too; the Case filter is applied
        # at pick time, not here.
        assert pool["video"] == ["videt"]

    def test_dispatch_registered(self, nlp):
        assert "double_cloze" in ALL_TYPES
        made = generate_exercises_from_sentences(
            [REX_SENT, FORMS_SENT], nlp=nlp, types=["double_cloze"], count_per_type=1,
        )
        assert len(made) == 1
        assert isinstance(made[0], DoubleClozeExercise)


class TestSerialize:
    def test_bank_shape(self, nlp, pool):
        ex = make_double_cloze_exercise(nlp, REX_SENT, passage_tokens=pool)
        d = serialize_exercise(ex, "double_cloze_001")
        assert d["type"] == "double_cloze"
        assert d["correct_answer_a"] == "rex"
        assert d["correct_answer_b"] == "puerum"
        assert d["correct_answer"] == "rex|puerum"
        assert d["display"]["sentence"] == "___A___ semper ___B___ videt"
        assert d["display"]["contrast_feature"] == "Case"
        assert d["metadata"]["morph_a"]["Case"] == "Nom"
        assert d["metadata"]["morph_b"]["Case"] == "Acc"
        assert d["metadata"]["lemma_a"] == "rex"

    def test_id_prefix(self, nlp, pool):
        ex = make_double_cloze_exercise(nlp, REX_SENT, passage_tokens=pool)
        assert re.fullmatch(r"double_cloze_[0-9a-f]{8}", serialize_exercises([ex])[0]["id"])


class TestSubstrate:
    def test_generated_from_machine(self):
        bank = bank_from_substrate(parsed_machine(REGIA), types=["double_cloze"],
                                   count_per_type=2, seed="dc-1")
        exs = bank["exercises"]
        assert len(exs) == 2, "two REGIA sentences hold a non-adjacent Nom/Acc pair"
        for ex in exs:
            assert ex["type"] == "double_cloze"
            assert ex["metadata"]["morph_a"]["Case"] != ex["metadata"]["morph_b"]["Case"]
            assert ex["metadata"]["lemma_a"] != ex["metadata"]["lemma_b"]
            assert ex["correct_answer_a"] in ex["display"]["options_a"]
            assert ex["correct_answer_b"] in ex["display"]["options_b"]
            assert len(ex["display"]["options_a"]) >= 3 and len(ex["display"]["options_b"]) >= 3
            assert not set(ex["display"]["options_a"]) & set(ex["display"]["options_b"])
            assert "___A___" in ex["display"]["sentence"]
            assert "___B___" in ex["display"]["sentence"]

    def test_small_passage_makes_no_card(self, monkeypatch):
        """Two sentences hold no lemma in three cases: without latincy-lexicon
        there is nothing to fill a blank's options with, so no card (there
        used to be two-option cards here)."""
        from latincy_learn.data import lexicon

        monkeypatch.setattr(lexicon, "available", lambda: False)
        bank = bank_from_substrate(make_machine(), types=["double_cloze"], count_per_type=2, seed="dc-1")
        assert bank["exercises"] == [] and not bank["skipped"]

    def test_options_come_from_passage(self, monkeypatch):
        from latincy_learn.data import lexicon

        monkeypatch.setattr(lexicon, "available", lambda: False)   # with it, missing cases are generated
        nlp, sentences, _, _ = read_machine(parsed_machine(REGIA))
        passage_forms = {t.text.lower() for s in sentences for t in nlp(s)}
        bank = bank_from_substrate(parsed_machine(REGIA), types=["double_cloze"],
                                   count_per_type=2, seed="dc-2")
        assert bank["exercises"]
        for ex in bank["exercises"]:
            for key in ("options_a", "options_b"):
                assert {o.lower() for o in ex["display"][key]} <= passage_forms
