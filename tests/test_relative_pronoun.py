"""Relative pronoun: gender/number from the antecedent, case from the clause."""
from __future__ import annotations

import random

import pytest

from latincy_learn.bank import serialize_exercise
from latincy_learn.base import ErrorType
from latincy_learn.exercises.relative_pronoun import QUI, qui_form, readings
from latincy_learn.generation import ALL_TYPES, available_types
from latincy_learn.textbook import make_relative_pronoun_exercise
from tests.conftest import PERSEUS, make_parsed


def test_table():
    assert len(QUI) == 10
    assert qui_form("Acc", "Sing", "Masc") == "quem" and qui_form("Abl", "Plur", "Fem") == "quibus"
    assert qui_form("Voc", "Sing", "Masc") is None
    assert len(readings("quae")) == 4      # nom sg f, nom pl f, nom pl n, acc pl n
    assert readings("nemo") == []


@pytest.fixture(scope="module")
def ex():
    nlp, s = make_parsed(PERSEUS)
    random.seed(0)
    return make_relative_pronoun_exercise(nlp, s[3])


def test_item(ex):
    p = ex.present()
    assert p["tokens"][p["target_index"]] == "_____"
    assert p["tokens"][p["head_index"]] == "Perseus"
    assert ex.answer == "quem" and "quem" in p["options"] and len(set(p["options"])) == 4


def test_one_distractor_per_rule(ex):
    kinds = {ex.evaluate(o).error_type for o in ex.present()["options"] if o != "quem"}
    assert kinds == {ErrorType.WRONG_GENDER, ErrorType.WRONG_NUMBER, ErrorType.WRONG_CASE}


def test_diagnosis(ex):
    assert ex.evaluate("QUEM").correct
    r = ex.evaluate("quam")
    assert r.error_type == ErrorType.WRONG_GENDER and r.detail["diff"] == {"Gender": ["Masc", "Fem"]}
    assert ex.evaluate("quos").error_type == ErrorType.WRONG_NUMBER
    assert ex.evaluate("qui").error_type == ErrorType.WRONG_CASE


def test_serialize_and_gating(ex):
    d = serialize_exercise(ex, "relative_pronoun_001")
    assert d["correct_answer"] == "quem" and d["metadata"]["antecedent"] == "Perseus"
    assert "relative_pronoun" in ALL_TYPES
    _, skipped = available_types(["relative_pronoun"], {"morph", "lemma"})
    assert skipped["relative_pronoun"]["unlock"] == "parser"


def test_none_without_relative_clause():
    nlp, s = make_parsed(PERSEUS)
    assert make_relative_pronoun_exercise(nlp, s[0]) is None
