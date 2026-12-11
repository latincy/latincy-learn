"""sentence_tiles: rebuild a just-read sentence from its shuffled words."""
from __future__ import annotations

import random

from latincy_learn.bank import serialize_exercise
from latincy_learn.exercises.sentence_tiles import SentenceTilesExercise, study_seconds
from latincy_learn.generation import ALL_TYPES, available_types
from latincy_learn.textbook import make_sentence_tiles_exercise
from tests.conftest import PERSEUS, make_parsed


def test_tiles_are_the_words_shuffled():
    nlp, s = make_parsed(PERSEUS)
    random.seed(0)
    ex = make_sentence_tiles_exercise(nlp, s[1])
    p = ex.present()
    words = ["Acrisius", "filiae", "magnam", "arcam", "dedit"]
    assert sorted(p["tiles"]) == sorted(words) and p["tiles"] != words
    assert p["study_seconds"] == study_seconds(5) == 6
    assert ex.answer == "Acrisius filiae magnam arcam dedit"


def test_grading_is_the_authors_order():
    ex = SentenceTilesExercise()
    ex.prepare(tokens=["Arcam", "Danae", "timebat", "."])
    assert ex.evaluate("arcam danae timebat").correct
    r = ex.evaluate("Danae arcam timebat")
    assert not r.correct and r.detail == {"in_place": 1, "total": 3}
    assert ex.evaluate(["Arcam", "Danae", "timebat"]).correct


def test_length_bounds_and_serialize():
    nlp, s = make_parsed(PERSEUS)
    assert make_sentence_tiles_exercise(nlp, s[4]) is None          # 3 words: too short
    random.seed(1)
    d = serialize_exercise(make_sentence_tiles_exercise(nlp, s[3]), "sentence_tiles_001")
    assert d["type"] == "sentence_tiles"
    assert d["words"] == ["Perseus", "quem", "rex", "timebat", "in", "insula", "vivebat"]
    assert set(d["display"]) == {"tokens", "tiles", "study_seconds", "instruction"}


def test_no_layers_needed():
    assert "sentence_tiles" in ALL_TYPES
    ok, skipped = available_types(["sentence_tiles"], set())
    assert ok == ["sentence_tiles"] and not skipped
