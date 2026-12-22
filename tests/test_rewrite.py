"""Clause rewrites: relative_rewrite (et is -> qui) and participle_rewrite
(relative clause -> participle)."""
from __future__ import annotations

import random

import pytest

from latincy_learn.bank import serialize_exercise
from latincy_learn.base import ErrorType
from latincy_learn.data import lexicon as lx
from latincy_learn.exercises.relative_rewrite import IS, is_form
from latincy_learn.generation import ALL_TYPES, available_types
from latincy_learn.textbook_rewrite import (
    make_participle_rewrite_exercise,
    make_relative_rewrite_exercise,
    relative_clauses,
)
from tests.conftest import PERSEUS, make_parsed

needs_lexicon = pytest.mark.skipif(not lx.available(), reason="latincy-lexicon not installed")

# "Rex puerum , qui currit , videt ." — subject relative, antecedent accusative
RUNNER = [
    [("Rex", "rex", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 6, ""),
     ("puerum", "puer", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 6, ""),
     (",", ",", "PUNCT", "", "punct", 4, ""),
     ("qui", "qui", "PRON", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 4, ""),
     ("currit", "curro", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin", "acl:relcl", 1, ""),
     (",", ",", "PUNCT", "", "punct", 4, ""),
     ("videt", "video", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 6, "")],
    # "Milites qui relicti erant pugnabant ." — perfect passive with auxiliary
    [("Milites", "miles", "NOUN", "Case=Nom|Gender=Masc|Number=Plur", "nsubj", 4, ""),
     ("qui", "qui", "PRON", "Case=Nom|Gender=Masc|Number=Plur", "nsubj:pass", 2, ""),
     ("relicti", "relinquo", "VERB", "Aspect=Perf|Case=Nom|Gender=Masc|Number=Plur|VerbForm=Part|Voice=Pass", "acl:relcl", 0, ""),
     ("erant", "sum", "AUX", "Mood=Ind|Number=Plur|Person=3|Tense=Past|VerbForm=Fin", "aux:pass", 2, ""),
     ("pugnabant", "pugno", "VERB", "Mood=Ind|Number=Plur|Person=3|Tense=Past|Aspect=Imp|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 4, "")],
]


def test_is_table():
    assert len(IS) == 10
    assert is_form("Acc", "Sing", "Masc") == "eum" and is_form("Gen", "Plur", "Fem") == "earum"
    assert is_form("Voc", "Sing", "Masc") is None


def test_relative_clauses_trim_punctuation():
    nlp, s = make_parsed(PERSEUS)
    (rel, clause, ante, start, end, want), = relative_clauses(nlp(s[3]))
    assert (rel.text, clause.text, ante.text, start, end) == ("quem", "timebat", "Perseus", 2, 4)
    assert want == {"Case": "Acc", "Number": "Sing", "Gender": "Masc"}


@pytest.fixture(scope="module")
def rewrite():
    nlp, s = make_parsed(PERSEUS)
    random.seed(0)
    return make_relative_rewrite_exercise(nlp, s[3])


def test_relative_rewrite_item(rewrite):
    p = rewrite.present()
    assert p["tokens"] == ["Perseus", "in", "insula", "vivebat", "et", "eum", "rex", "timebat", "."]
    assert p["tokens"][p["target_index"]] == "eum" and p["tokens"][p["head_index"]] == "Perseus"
    assert rewrite.answer == "Perseus, quem rex timebat, in insula vivebat."


def test_relative_rewrite_grading(rewrite):
    assert rewrite.evaluate("Perseus quem rex timebat in insula vivebat").correct   # punctuation ignored
    r = rewrite.evaluate("Perseus, quam rex timebat, in insula vivebat.")
    assert r.error_type == ErrorType.WRONG_GENDER and r.detail["diff"] == {"Gender": ["Masc", "Fem"]}
    assert rewrite.evaluate("Perseus, qui rex timebat, in insula vivebat.").error_type == ErrorType.WRONG_CASE
    assert not rewrite.evaluate("Perseus in insula vivebat, quem rex timebat.").correct


def test_relative_rewrite_serialize(rewrite):
    d = serialize_exercise(rewrite, "relative_rewrite_001")
    assert d["type"] == "relative_rewrite" and d["loose"] is True
    assert d["accepted"] == [rewrite.answer]
    assert d["target_features"] == {"Case": "Acc", "Number": "Sing", "Gender": "Masc"}
    assert "Case=Acc|Number=Sing|Gender=Fem" in d["analyses"]["quam"]
    assert "relative_rewrite" in ALL_TYPES
    _, skipped = available_types(["relative_rewrite"], {"morph", "lemma"})
    assert skipped["relative_rewrite"]["unlock"] == "parser"


def test_relative_rewrite_none_without_clause():
    nlp, s = make_parsed(PERSEUS)
    assert make_relative_rewrite_exercise(nlp, s[0]) is None


@needs_lexicon
def test_participle_present_active():
    nlp, s = make_parsed(RUNNER)
    random.seed(0)
    ex = make_participle_rewrite_exercise(nlp, s[0], orthography=lx.Orthography(" ".join(s)))
    p = ex.present()
    assert ex.answer == "currentem"
    assert p["tokens"] == ["Rex", "puerum", ",", "_____", ",", "videt", "."]
    assert p["source_span"] == [3, 4] and p["tokens"][p["head_index"]] == "puerum"
    # the relative's own case (nominative) is the classic slip
    r = ex.evaluate("currens")
    assert r.error_type == ErrorType.WRONG_CASE and r.detail["diff"] == {"Case": ["Acc", "Nom"]}
    wrong_tense = next(o for o, f in ex._options.items() if f["Tense"] == "Past")
    assert ex.evaluate(wrong_tense).error_type == ErrorType.WRONG_TENSE


@needs_lexicon
def test_participle_perfect_passive_drops_auxiliary():
    nlp, s = make_parsed(RUNNER)
    random.seed(0)
    ex = make_participle_rewrite_exercise(nlp, s[1])
    assert ex.answer == "relicti"
    assert ex.present()["tokens"] == ["Milites", "_____", "pugnabant", "."]
    d = serialize_exercise(ex, "participle_rewrite_001")
    assert d["correct_answer"] == "relicti" and set(d["display"]["options"]) == set(ex._options)


def test_participle_rewrite_needs_lexicon():
    _, skipped = available_types(["participle_rewrite"], {"morph", "lemma", "syntax"})
    assert skipped["participle_rewrite"]["missing"] == ["lexicon"]
    assert skipped["participle_rewrite"]["install"] == "latincy-learn[lexicon]"


def test_participle_rewrite_skips_object_relatives():
    nlp, s = make_parsed(PERSEUS)
    assert make_participle_rewrite_exercise(nlp, s[3]) is None    # quem is the object


@needs_lexicon
def test_participle_subject_tagged_vocative_reads_as_nominative():
    """LatinCy tags a sentence-initial subject Voc ('Puer, qui currebat, cecidit.');
    a subject can't be vocative, so the participle agrees in the nominative."""
    nlp, s = make_parsed([[
        ("Puer", "puer", "NOUN", "Case=Voc|Gender=Masc|Number=Sing", "nsubj", 5, ""),
        (",", ",", "PUNCT", "", "punct", 3, ""),
        ("qui", "qui", "PRON", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 3, ""),
        ("currebat", "curro", "VERB", "Aspect=Imp|Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin|Voice=Act",
         "acl:relcl", 0, ""),
        (",", ",", "PUNCT", "", "punct", 0, ""),
        ("cecidit", "cado", "VERB", "Aspect=Perf|Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin|Voice=Act",
         "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 5, ""),
    ]])
    random.seed(0)
    ex = make_participle_rewrite_exercise(nlp, s[0])
    assert ex.answer == "currens" and ex.present()["tokens"] == ["Puer", ",", "_____", ",", "cecidit", "."]
