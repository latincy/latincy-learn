"""Dependency click — find the subject / object / modified word; syntax layer only."""
from __future__ import annotations
import re

from latincy_learn.bank import serialize_exercise, serialize_exercises
from latincy_learn.base import ErrorType
from latincy_learn.data.substrate import (
    SubstrateDoc,
    SubstrateNLP,
    SubstrateToken,
    bank_from_substrate,
    read_machine,
)
from latincy_learn.exercises.dep_click import RELATION_PROMPTS, DependencyClickExercise
from latincy_learn.generation import ALL_TYPES, make_dep_click_exercise
from tests.test_substrate import S1, S2, make_machine


def _nlp():
    nlp, _, _, _ = read_machine(make_machine(with_syntax=True))
    return nlp


def _amod_only_nlp():
    """'magna bella' — an adjective and its head, no verb: only amod fires."""
    bella = SubstrateToken(text="bella", i=1, lemma="bellum", pos="NOUN",
                           feats={"Case": "Acc"}, dep="root")
    magna = SubstrateToken(text="magna", i=0, lemma="magnus", pos="ADJ",
                           feats={"Case": "Acc"}, dep="amod")
    magna.head = bella
    bella.children.append(magna)
    nlp = SubstrateNLP()
    nlp.register("magna bella", SubstrateDoc([magna, bella]))
    return nlp


class TestFactory:
    def test_subject_first(self):
        ex = make_dep_click_exercise(_nlp(), S1, relations=("nsubj",))
        assert ex is not None
        assert ex._relation == "nsubj"
        assert ex.prompt_form == "manet" and ex.answer_form == "Amicitia"

    def test_second_sentence(self):
        ex = make_dep_click_exercise(_nlp(), S2, relations=("nsubj",))
        assert (ex._relation, ex.prompt_form, ex.answer_form) == ("nsubj", "gerebant", "Romani")

    def test_amod_fallback(self):
        ex = make_dep_click_exercise(_amod_only_nlp(), "magna bella")
        assert ex is not None
        assert (ex._relation, ex.prompt_form, ex.answer_form) == ("amod", "magna", "bella")

    def test_none_without_syntax(self):
        nlp, _, _, _ = read_machine(make_machine())      # no syntax layer: all roots
        assert make_dep_click_exercise(nlp, S1) is None

    def test_registered(self):
        assert "dep_click" in ALL_TYPES


class TestExercise:
    def test_present(self):
        ex = make_dep_click_exercise(_nlp(), S1, relations=("nsubj",))
        p = ex.present()
        assert p["type"] == "dep_click"
        assert p["tokens"] == S1.split()
        assert p["prompt_index"] == 5 and p["relation"] == "nsubj"
        assert p["instruction"] == RELATION_PROMPTS["nsubj"].format(form="manet")

    def test_evaluate_by_index_and_form(self):
        ex = make_dep_click_exercise(_nlp(), S1, relations=("nsubj",))
        assert ex.evaluate(0).correct
        assert ex.evaluate("0").correct
        assert ex.evaluate("amicitia").correct
        bad = ex.evaluate(3)                              # rebus (obl)
        assert not bad.correct
        assert bad.error_type == ErrorType.UNKNOWN
        assert bad.expected == "Amicitia" and bad.received == "rebus"
        assert bad.detail["received_dep"] == "obl"
        fb = ex.feedback()
        assert fb["correct"] is False and fb["expected"] == "Amicitia"

    def test_unknown_form(self):
        ex = make_dep_click_exercise(_nlp(), S1, relations=("nsubj",))
        r = ex.evaluate("nusquam")
        assert not r.correct and r.detail["received_index"] is None


class TestSerialize:
    def test_bank_shape(self):
        ex = make_dep_click_exercise(_nlp(), S2, relations=("nsubj",))
        d = serialize_exercise(ex, "dep_click_001")
        assert d["type"] == "dep_click"
        assert d["display"]["tokens"] == S2.split()
        assert d["display"]["prompt_index"] == 3
        assert d["correct_index"] == 0 and d["correct_answer"] == "Romani"
        assert d["metadata"] == {"deprel": "nsubj", "prompt_lemma": "gero", "prompt_pos": "VERB"}

    def test_id_prefix(self):
        ex = make_dep_click_exercise(_nlp(), S1, relations=("nsubj",))
        assert re.fullmatch(r"dep_click_[0-9a-f]{8}", serialize_exercises([ex])[0]["id"])


class TestSubstrate:
    def test_generated_when_parsed(self):
        bank = bank_from_substrate(make_machine(with_syntax=True),
                                   types=["dep_click"], count_per_type=2, seed="dep-1")
        assert bank["exercise_count"] == 2 and not bank["skipped"]
        for ex in bank["exercises"]:
            assert ex["display"]["tokens"][ex["correct_index"]] == ex["correct_answer"]

    def test_skipped_without_parser(self, capsys):
        bank = bank_from_substrate(make_machine(), types=["dep_click"], seed="dep-2")
        assert bank["exercises"] == []
        assert bank["skipped"] == {"dep_click": {"missing": ["syntax"], "unlock": "parser"}}
        assert "add 'parser' to reader.toml components" in capsys.readouterr().err


class TestNewRelations:
    """D'Ooge §47: direct and indirect objects, the genitive of the possessor;
    plus the relative antecedent (Initium §III, analysis direction)."""

    def _ex(self, k, rel):
        from tests.conftest import PERSEUS, make_parsed
        nlp, s = make_parsed(PERSEUS)
        return make_dep_click_exercise(nlp, s[k], relations=(rel,))

    def test_iobj(self):
        ex = self._ex(1, "iobj")
        assert (ex.prompt_form, ex.answer_form) == ("dedit", "filiae")

    def test_genitive_possessor(self):
        ex = self._ex(2, "nmod")
        assert (ex.prompt_form, ex.answer_form) == ("puerum", "regis")

    def test_relative_antecedent(self):
        ex = self._ex(3, "acl:relcl")
        assert (ex.prompt_form, ex.answer_form) == ("quem", "Perseus")
        assert "quem" in ex.present()["instruction"]

    def test_random_choice_among_present_relations(self):
        import random
        from tests.conftest import PERSEUS, make_parsed
        nlp, s = make_parsed(PERSEUS)
        seen = set()
        for seed in range(30):
            random.seed(seed)
            seen.add(make_dep_click_exercise(nlp, s[1])._relation)
        assert seen == {"nsubj", "obj", "iobj", "amod"}


# -- several right answers, near answers, and the double-subject skip ---------------

def _doc(sentence, rows):
    """rows: (text, pos, dep, head index, case). The root is its own head."""
    toks = [SubstrateToken(text=t, i=i, lemma=t.lower(), pos=p, feats={"Case": c} if c else {}, dep=d)
            for i, (t, p, d, _, c) in enumerate(rows)]
    for tok, (_, _, _, h, _) in zip(toks, rows):
        tok.head = toks[h]
        if toks[h] is not tok:
            toks[h].children.append(tok)
    nlp = SubstrateNLP()
    nlp.register(sentence, SubstrateDoc(toks))
    return nlp


class TestAlternatives:
    def test_two_subjects_on_one_verb_are_not_asked(self):
        # the parser's reading of "Avus eius Acrisius appellabatur": a predicate
        # nominative filed as a second subject
        s = "Avus eius Acrisius appellabatur"
        nlp = _doc(s, [("Avus", "NOUN", "nsubj:pass", 3, "Nom"), ("eius", "PRON", "det", 0, "Gen"),
                       ("Acrisius", "PROPN", "nsubj:pass", 3, "Nom"), ("appellabatur", "VERB", "root", 3, None)])
        assert make_dep_click_exercise(nlp, s, relations=("nsubj",)) is None

    def test_predicate_nominal_is_near_not_right(self):
        s = "Avus eius Acrisius appellabatur"
        nlp = _doc(s, [("Avus", "NOUN", "nsubj:pass", 3, "Nom"), ("eius", "PRON", "det", 0, "Gen"),
                       ("Acrisius", "PROPN", "xcomp", 3, "Nom"), ("appellabatur", "VERB", "root", 3, None)])
        ex = make_dep_click_exercise(nlp, s, relations=("nsubj",))
        assert (ex._answer_idx, ex._also, ex._near) == (0, (), (2,))
        near = ex.evaluate(2)
        assert near.correct is False and near.detail["near"] is True
        assert ex.feedback()["near"] is True
        assert ex.evaluate(1).detail["near"] is False
        item = serialize_exercise(ex, "dep_click_001")
        assert item["near_indices"] == [2] and "correct_indices" not in item
        assert item["display"]["near_feedback"]

    def test_appositive_is_near_and_name_part_is_right(self):
        s = "Gaius Iulius , consul , Galliam vicit"
        nlp = _doc(s, [("Gaius", "PROPN", "nsubj", 6, "Nom"), ("Iulius", "PROPN", "flat", 0, "Nom"),
                       (",", "PUNCT", "punct", 3, None), ("consul", "NOUN", "appos", 0, "Nom"),
                       (",", "PUNCT", "punct", 3, None), ("Galliam", "PROPN", "obj", 6, "Acc"),
                       ("vicit", "VERB", "root", 6, None)])
        ex = make_dep_click_exercise(nlp, s, relations=("nsubj",))
        assert (ex._answer_idx, ex._also, ex._near) == (0, (1,), (3,))
        assert ex.evaluate(1).correct is True and ex.evaluate("Iulius").correct is True
        item = serialize_exercise(ex, "dep_click_001")
        assert item["correct_indices"] == [0, 1] and item["correct_index"] == 0

    def test_coordinated_subjects_are_both_right(self):
        s = "Marcus et Iulia ambulant"
        nlp = _doc(s, [("Marcus", "PROPN", "nsubj", 3, "Nom"), ("et", "CCONJ", "cc", 2, None),
                       ("Iulia", "PROPN", "conj", 0, "Nom"), ("ambulant", "VERB", "root", 3, None)])
        ex = make_dep_click_exercise(nlp, s, relations=("nsubj",))
        assert ex.correct_indices == [0, 2] and ex._near == ()
        assert ex.present()["near_feedback"] == ""

    def test_two_objects_are_both_right(self):
        s = "Magister pueros grammaticam docet"
        nlp = _doc(s, [("Magister", "NOUN", "nsubj", 3, "Nom"), ("pueros", "NOUN", "obj", 3, "Acc"),
                       ("grammaticam", "NOUN", "obj", 3, "Acc"), ("docet", "VERB", "root", 3, None)])
        ex = make_dep_click_exercise(nlp, s, relations=("obj",))
        assert ex.correct_indices == [1, 2]

    def test_other_relations_have_neither(self):
        ex = make_dep_click_exercise(_amod_only_nlp(), "magna bella")
        assert (ex._also, ex._near) == ((), ())
        assert "near_indices" not in serialize_exercise(ex, "dep_click_001")
