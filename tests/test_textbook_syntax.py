"""Textbook syntax family: wh_question, case_function, word_order (syntax + morph layers)."""
from __future__ import annotations
import re

import random

import pytest

from latincy_learn.bank import serialize_exercise, serialize_exercises
from latincy_learn.exercises.case_function import FUNCTIONS, classify
from latincy_learn.exercises.wh_question import animacy_basis, interrogative
from latincy_learn.generation import ALL_TYPES, available_types, generate_exercises_from_sentences
from latincy_learn.textbook import (
    make_case_function_exercise,
    make_wh_question_exercise,
    make_word_order_exercise,
)
from tests.conftest import PERSEUS, make_parsed


@pytest.fixture(scope="module")
def parsed():
    return make_parsed(PERSEUS)


def _all(factory, nlp, sentence, seeds=range(20), **kw):
    out = []
    for seed in seeds:
        random.seed(seed)
        ex = factory(nlp, sentence, **kw)
        if ex is not None:
            out.append(ex)
    return out


class TestInterrogative:
    @pytest.mark.parametrize("case,number,gender,rel,want", [
        ("Nom", "Sing", "Fem", "nsubj", "quis"),
        ("Nom", "Plur", "Masc", "nsubj", "qui"),
        ("Nom", "Plur", "Neut", "nsubj", "quae"),
        ("Nom", "Plur", "Fem", "nsubj", "quae"),
        ("Nom", "Sing", "Neut", "nsubj", "quid"),
        ("Acc", "Sing", "Masc", "obj", "quem"),
        ("Acc", "Plur", "Masc", "obj", "quem"),     # objects asked in the singular
        ("Acc", "Sing", "Neut", "obj", "quid"),
        ("Dat", "Sing", "Fem", "iobj", "cui"),
        ("Gen", "Sing", "Masc", "nmod", "cuius"),
        ("Abl", "Sing", "Fem", "obl", None),
    ])
    def test_table(self, case, number, gender, rel, want):
        assert interrogative(case, number, gender, rel) == want


class TestWhQuestion:
    def test_questions_and_answers(self, parsed):
        nlp, s = parsed
        got = {(q._question, q.answer) for q in _all(make_wh_question_exercise, nlp, s[1])}
        assert got == {
            ("Quis filiae magnam arcam dedit?", "Acrisius"),
            ("Cui Acrisius magnam arcam dedit?", "filiae"),
        }

    def test_answer_is_the_whole_phrase(self, parsed):
        nlp, s = parsed
        got = {(q._question, q.answer) for q in _all(make_wh_question_exercise, nlp, s[3])}
        # punctuation inside the subtree doesn't break it; relative clause belongs to the answer
        assert got == {("Quis in insula vivebat?", "Perseus quem rex timebat")}

    def test_coordinated_subject_is_not_asked(self):
        verb = "Mood=Ind|Number=Plur|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin"
        fem, masc = "Case=Nom|Gender=Fem|Number=Plur", "Case=Nom|Gender=Masc|Number=Plur"
        nlp, s = make_parsed([
            # 0 "Puellae et pueri currunt ." (pueri conj of Puellae)
            [("Puellae", "puella", "NOUN", fem, "nsubj", 3, ""), ("et", "et", "CCONJ", "", "cc", 2, ""),
             ("pueri", "puer", "NOUN", masc, "conj", 0, ""), ("currunt", "curro", "VERB", verb, "root", None, ""),
             (".", ".", "PUNCT", "", "punct", 3, "")],
            # 1 the same words, both nouns nsubj of the verb
            [("Puellae", "puella", "NOUN", fem, "nsubj", 3, ""), ("et", "et", "CCONJ", "", "cc", 2, ""),
             ("pueri", "puer", "NOUN", masc, "nsubj", 3, ""), ("currunt", "curro", "VERB", verb, "root", None, ""),
             (".", ".", "PUNCT", "", "punct", 3, "")],
            # 2 "Mater et pater filium amant ." (singular conjuncts, plural verb)
            [("Mater", "mater", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 4, ""),
             ("et", "et", "CCONJ", "", "cc", 2, ""),
             ("pater", "pater", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "conj", 0, ""),
             ("filium", "filius", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 4, ""),
             ("amant", "amo", "VERB", verb, "root", None, ""), (".", ".", "PUNCT", "", "punct", 4, "")],
            # 3 "Puellae currunt ." (a plain feminine plural subject is still asked)
            [("Puellae", "puella", "NOUN", fem, "nsubj", 1, ""), ("currunt", "curro", "VERB", verb, "root", None, ""),
             (".", ".", "PUNCT", "", "punct", 1, "")],
        ])
        assert _all(make_wh_question_exercise, nlp, s[0]) == []
        assert _all(make_wh_question_exercise, nlp, s[1]) == []
        assert {(q._question, q.answer) for q in _all(make_wh_question_exercise, nlp, s[2])} == {
            ("Quem mater et pater amant?", "filium")}
        assert {(q._question, q.answer) for q in _all(make_wh_question_exercise, nlp, s[3])} == {
            ("Quae currunt?", "Puellae")}

    def test_two_objects_are_not_coordination(self):
        nlp, s = make_parsed([
            # "Magister pueros grammaticam docet ." (double accusative, both obj)
            [("Magister", "magister", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 3, ""),
             ("pueros", "puer", "NOUN", "Case=Acc|Gender=Masc|Number=Plur", "obj", 3, ""),
             ("grammaticam", "grammatica", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 3, ""),
             ("docet", "doceo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin",
              "root", None, ""), (".", ".", "PUNCT", "", "punct", 3, "")],
        ])
        got = {(q._question, q.answer) for q in _all(make_wh_question_exercise, nlp, s[0])}
        assert ("Quem magister grammaticam docet?", "pueros") in got

    def test_never_guesses_animacy(self, parsed):
        nlp, s = parsed
        # 'arcam' (a thing, feminine, not neuter, not a person noun): no "Quem…?"
        for q in _all(make_wh_question_exercise, nlp, s[1]) + _all(make_wh_question_exercise, nlp, s[4]):
            assert "arcam" not in q.answer.lower()

    def test_animacy_basis(self, parsed):
        nlp, s = parsed
        d0, d1 = nlp(s[0]), nlp(s[1])
        assert animacy_basis(d0[0]) == "entity"           # Danae
        assert animacy_basis(d0[1]) == "animate_lemma"    # filium
        assert animacy_basis(d1[3]) is None               # arcam

    def test_evaluate_any_word_of_the_answer(self, parsed):
        nlp, s = parsed
        q = next(q for q in _all(make_wh_question_exercise, nlp, s[0]) if q.answer == "filium Perseum")
        assert q._question == "Quem Danae peperit?"
        assert q.evaluate(1).correct and q.evaluate(2).correct
        assert q.evaluate("filium").correct and q.evaluate("filium Perseum").correct
        assert not q.evaluate(0).correct
        assert q.feedback()["expected"] == "filium Perseum"

    def test_serialize(self, parsed):
        nlp, s = parsed
        q = next(q for q in _all(make_wh_question_exercise, nlp, s[0]) if q.answer == "Danae")
        d = serialize_exercise(q, "wh_question_001")
        assert d["type"] == "wh_question"
        assert d["display"]["question"] == "Quis filium Perseum peperit?"
        assert d["correct_indices"] == [0] and d["correct_index"] == 0
        assert d["metadata"] == {"relation": "nsubj", "interrogative_basis": "entity"}
        assert re.fullmatch(r"wh_question_[0-9a-f]{8}", serialize_exercises([q])[0]["id"])


class TestCaseFunction:
    def test_classify(self, parsed):
        nlp, s = parsed
        got = {t.text: classify(t) for k in range(5) for t in nlp(s[k]) if t.pos_ in ("NOUN", "PROPN")}
        assert got["Danae"] == "subject"
        assert got["filium"] == "direct_object"
        assert got["Perseum"] == "apposition"
        assert got["filiae"] == "indirect_object"
        assert got["regis"] == "genitive_modifier"
        assert got["insula"] == "object_of_preposition"

    def test_exercise(self, parsed):
        nlp, s = parsed
        exs = _all(make_case_function_exercise, nlp, s[1])
        fns = {e._function for e in exs}
        assert fns <= {"subject", "indirect_object", "direct_object"} and len(fns) >= 2
        ex = exs[0]
        p = ex.present()
        assert FUNCTIONS[ex._function] in p["options"] and len(p["options"]) == 4
        assert len(set(p["options"])) == 4
        assert ex.evaluate(FUNCTIONS[ex._function]).correct
        d = serialize_exercise(ex, "case_function_001")
        assert d["display"]["tokens"][d["display"]["target_index"]] == p["form"]
        assert d["correct_answer"] in d["display"]["options"]

    def test_distractors_share_the_case(self, parsed):
        nlp, s = parsed
        ex = next(e for e in _all(make_case_function_exercise, nlp, s[3]) if e._function == "object_of_preposition")
        assert "ablative (adverbial)" in ex.present()["options"]


class TestWordOrder:
    def test_fronted_object(self, parsed):
        nlp, s = parsed
        ex = make_word_order_exercise(nlp, s[4])
        assert (ex._tokens[ex._answer], ex._pattern) == ("Arcam", "object_before_subject")
        assert ex.evaluate(0).correct and not ex.evaluate(1).correct
        d = serialize_exercise(ex, "word_order_001")
        assert d["correct_index"] == 0 and d["metadata"] == {"pattern": "object_before_subject"}

    def test_relative_pronoun_is_not_marked(self, parsed):
        nlp, s = parsed
        assert make_word_order_exercise(nlp, s[3]) is None
        for k in (0, 1, 2):                               # unmarked SOV
            assert make_word_order_exercise(nlp, s[k]) is None


class TestRegistry:
    def test_registered_and_layer_gated(self, parsed):
        nlp, s = parsed
        for t in ("wh_question", "case_function", "word_order"):
            assert t in ALL_TYPES
        ok, skipped = available_types(["wh_question", "case_function", "word_order"], {"morph", "lemma"})
        assert ok == [] and all(v["unlock"] == "parser" for v in skipped.values())
        made = generate_exercises_from_sentences(
            s, nlp=nlp, types=["wh_question", "case_function", "word_order"], count_per_type=2,
        )
        assert {type(e).__name__ for e in made} == {"WhQuestionExercise", "CaseFunctionExercise", "WordOrderExercise"}


class TestLatinCyRelativeTagging:
    """LatinCy emits no PronType for relatives: lemma qui + PRON + an acl:relcl
    head is the signal (regression: relative_pronoun made 0 drills on Ritchie's,
    word_order flagged fronted relatives as 'marked')."""

    def _nlp(self):
        return make_parsed([[
            ("Multa", "multus", "ADJ", "Case=Acc|Gender=Neut|Number=Plur", "obj", 3, ""),
            ("poetae", "poeta", "NOUN", "Case=Nom|Gender=Masc|Number=Plur", "nsubj", 3, ""),
            ("de", "de", "ADP", "", "case", 3, ""),
            ("narrant", "narro", "VERB", "Mood=Ind|Number=Plur|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin", "root", None, ""),
            (",", ",", "PUNCT", "", "punct", 6, ""),
            ("quae", "qui", "PRON", "Case=Acc|Gender=Neut|Number=Plur", "obj", 6, ""),   # no PronType
            ("audiunt", "audio", "VERB", "Mood=Ind|Number=Plur|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin", "acl:relcl", 0, ""),
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ]])

    def test_is_relative_without_prontype(self):
        from latincy_learn import syntax as syn
        nlp, s = self._nlp()
        doc = nlp(s[0])
        assert syn.is_relative(doc[5]) and syn.is_wh(doc[5])
        assert not syn.is_relative(doc[0])

    def test_relative_pronoun_fires(self):
        from latincy_learn.textbook import make_relative_pronoun_exercise
        nlp, s = self._nlp()
        ex = make_relative_pronoun_exercise(nlp, s[0])
        assert ex is not None and ex.answer == "quae" and ex._tokens[ex._antecedent] == "Multa"

    def test_fronted_relative_is_not_marked(self):
        nlp, s = self._nlp()
        ex = make_word_order_exercise(nlp, s[0])
        # 'Multa' (obj before subject in the main clause) is marked; 'quae' never is
        assert ex is None or ex._tokens[ex._answer] != "quae"
