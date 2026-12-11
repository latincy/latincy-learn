"""Who is who — gap the name, choose among the passage's other names; entity layer."""
from __future__ import annotations
import re

import json

import pytest

from latincy_learn.bank import serialize_exercise, serialize_exercises
from latincy_learn.base import ErrorType
from latincy_learn.data.kb import describe, load_kb
from latincy_learn.data.substrate import bank_from_substrate, read_machine
from latincy_learn.exercises.who_is_who import WhoIsWhoExercise
from latincy_learn.generation import (
    ALL_TYPES,
    make_who_is_who_exercise,
    passage_entities,
)
from tests.conftest import REGIA, parsed_machine
from tests.test_substrate import S1, S2, S3, make_machine


def _nlp(**kw):
    nlp, sentences, _, _ = read_machine(make_machine(extra_sentence=True, **kw))
    return nlp, " ".join(sentences)


# Four people, one per sentence (the three-sentence machine names two peoples,
# Romani / Romanos and Galli: too few for a card now that one name is one option).
ACRISIUS = "Acrisius regem timebat ."
PERSEUS = "Perseus cum matre pueri vivebat ."
PEOPLE = {"Acrisius", "Danae", "Iuppiter", "Perseus"}


def _regia():
    nlp, sentences, _, _ = read_machine(parsed_machine(REGIA))
    return nlp, " ".join(sentences)


@pytest.fixture
def kb_file(tmp_path):
    rows = [
        {"label": "Romani", "aliases": ["Romanus"], "entity_type": "NORP",
         "description": "the people of Rome"},
        {"label": "Galli", "aliases": [], "entity_type": "NORP", "description": ""},
        {"label": "Perseus", "aliases": ["Perseus of Argos"], "entity_type": "PERSON",
         "description": "son of Danae and Jupiter"},
    ]
    p = tmp_path / "kb.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    return p


class TestKB:
    def test_load_and_describe(self, kb_file):
        kb = load_kb(kb_file)
        assert set(kb) == {"romani", "romanus", "galli", "perseus", "perseus of argos"}
        assert describe(kb, "ROMANI") == "the people of Rome"
        assert describe(kb, "Romanos", "Romanus") == "the people of Rome"   # alias/lemma fallback
        assert describe(kb, "Galli") == ""                                  # present, no description
        assert describe(kb, "nemo") == "" and describe(None, "Romani") == ""


class TestPassageEntities:
    def test_pool(self):
        nlp, text = _nlp()
        pool = passage_entities(nlp, text)
        assert [(e["text"], e["type"], e["case"], e["lemma"]) for e in pool] == [
            ("Romani", "NORP", "Nom", "Romanus"),
            ("Galli", "NORP", "Nom", "Gallus"),
            ("Romanos", "NORP", "Acc", "Romanus"),
        ]
        assert all(e["description"] == "" for e in pool)

    def test_pool_with_kb(self, kb_file):
        nlp, text = _nlp()
        pool = passage_entities(nlp, text, kb=load_kb(kb_file))
        by = {e["text"]: e["description"] for e in pool}
        assert by["Romani"] == "the people of Rome"
        assert by["Romanos"] == "the people of Rome"   # via lemma alias
        assert by["Galli"] == ""


class TestFactory:
    def test_gaps_name_with_same_type_distractors(self):
        nlp, text = _regia()
        ex = make_who_is_who_exercise(nlp, ACRISIUS, entity_pool=passage_entities(nlp, text))
        assert ex is not None
        assert ex.target == "Acrisius" and ex._ent_type == "PERSON"
        p = ex.present()
        assert p["sentence"] == "_____ regem timebat."
        assert set(p["options"]) == PEOPLE

    def test_another_form_of_the_answer_is_no_option(self):
        """Romani is gapped; Romanos is the same people, so only Galli is
        left to offer: one distractor, no card (it used to be a card whose
        options were Romani / Galli / Romanos)."""
        nlp, text = _nlp()
        assert make_who_is_who_exercise(nlp, S2, entity_pool=passage_entities(nlp, text)) is None

    def test_strict_without_two_same_type_names(self):
        nlp, _, _, _ = read_machine(make_machine())       # only Romani in the passage
        assert make_who_is_who_exercise(nlp, S2) is None

    def test_none_without_entities(self):
        nlp, text = _nlp()
        assert make_who_is_who_exercise(nlp, S1, entity_pool=passage_entities(nlp, text)) is None

    def test_names_in_the_sentence_are_not_distractors(self):
        nlp, text = _nlp()
        ex = make_who_is_who_exercise(nlp, S3, entity_pool=passage_entities(nlp, text))
        # S3 holds Galli and Romanos; only Romani is elsewhere -> fewer than 2 -> strict None
        assert ex is None

    def test_registered(self):
        assert "who_is_who" in ALL_TYPES

    def test_prefix_name_is_still_a_distractor(self):
        """'Danae' is not in 'filiam Danaen habebat' — token match, not substring."""
        from latincy_learn.data.substrate import SubstrateDoc, SubstrateNLP, SubstrateToken

        def person(text, i, case):
            return SubstrateToken(text=text, i=i, lemma="danae" if text.startswith("Danae") else text.lower(),
                                  pos="PROPN", feats={"Case": case}, ent_type="PERSON", ent_iob="B")

        sent = "filiam Danaen habebat ."
        doc = SubstrateDoc([
            SubstrateToken(text="filiam", i=0, lemma="filia", pos="NOUN", feats={"Case": "Acc"}),
            person("Danaen", 1, "Acc"),
            SubstrateToken(text="habebat", i=2, lemma="habeo", pos="VERB"),
            SubstrateToken(text=".", i=3, pos="PUNCT"),
        ])
        nlp = SubstrateNLP()
        nlp.register(sent, doc)
        pool = [
            {"text": "Danaen", "type": "PERSON", "case": "Acc", "lemma": "danae", "description": ""},
            {"text": "Danae", "type": "PERSON", "case": "Nom", "lemma": "danae", "description": ""},
            {"text": "Iuppiter", "type": "PERSON", "case": "Nom", "lemma": "iuppiter", "description": ""},
            {"text": "Perseum", "type": "PERSON", "case": "Acc", "lemma": "perseus", "description": ""},
        ]
        ex = make_who_is_who_exercise(nlp, sent, entity_pool=pool)
        # "Danae" is not in the sentence (token match), but it is the answer
        # in another case: not an option either.
        assert set(ex.present()["options"]) == {"Danaen", "Iuppiter", "Perseum"}
        assert ex.evaluate("Iuppiter").error_type == ErrorType.WRONG_LEMMA_SAME_POS


class TestExercise:
    def _ex(self):
        nlp, text = _regia()
        return make_who_is_who_exercise(nlp, ACRISIUS, entity_pool=passage_entities(nlp, text))

    def test_evaluate(self):
        ex = self._ex()
        assert ex.evaluate("acrisius").correct
        wrong_name = ex.evaluate("Danae")
        assert not wrong_name.correct and wrong_name.error_type == ErrorType.WRONG_LEMMA_SAME_POS
        assert ex.evaluate("Hannibal").error_type == ErrorType.UNKNOWN
        fb = ex.feedback()
        assert fb["correct"] is False and fb["expected"] == "Acrisius"

    def test_evaluate_wrong_form_of_the_right_name(self):
        """The factory no longer offers one, but a card that does still grades it."""
        nlp, _ = _nlp()
        ex = WhoIsWhoExercise(nlp=nlp)
        ex.prepare(sentence=S2, span=(0, 1), options=["Romani", "Galli", "Romanos"], ent_type="NORP",
                   lemmas={"Romani": "Romanus", "Galli": "Gallus", "Romanos": "Romanus"})
        wrong_form = ex.evaluate("Romanos")
        assert not wrong_form.correct and wrong_form.error_type == ErrorType.WRONG_CASE

    def test_hint_from_kb(self, kb_file):
        nlp, text = _regia()
        pool = passage_entities(nlp, text, kb=load_kb(kb_file))
        ex = make_who_is_who_exercise(nlp, PERSEUS, entity_pool=pool)
        assert ex.present()["hint"] == "son of Danae and Jupiter"


class TestSerialize:
    def test_bank_shape(self, kb_file):
        nlp, text = _regia()
        pool = passage_entities(nlp, text, kb=load_kb(kb_file))
        ex = make_who_is_who_exercise(nlp, PERSEUS, entity_pool=pool)
        d = serialize_exercise(ex, "who_is_who_001")
        assert d["type"] == "who_is_who"
        assert d["correct_answer"] == "Perseus"
        assert d["display"]["options"][d["correct_index"]] == "Perseus"
        assert d["display"]["hint"] == "son of Danae and Jupiter"
        assert d["metadata"] == {"ent_type": "PERSON", "lemma": "perseus",
                                 "kb_description": "son of Danae and Jupiter", "span": [0, 1]}

    def test_id_prefix(self):
        nlp, text = _regia()
        ex = make_who_is_who_exercise(nlp, ACRISIUS, entity_pool=passage_entities(nlp, text))
        assert re.fullmatch(r"who_is_who_[0-9a-f]{8}", serialize_exercises([ex])[0]["id"])


class TestSubstrate:
    def test_generated_from_machine(self, kb_file):
        bank = bank_from_substrate(parsed_machine(REGIA), types=["who_is_who"],
                                   count_per_type=4, seed="www-1", kb=load_kb(kb_file))
        exs = bank["exercises"]
        assert len(exs) == 4 and not bank["skipped"]           # one sentence per person
        assert {e["correct_answer"] for e in exs} == PEOPLE
        assert all(set(e["display"]["options"]) == PEOPLE for e in exs)
        hints = {e["correct_answer"]: e["display"]["hint"] for e in exs}
        assert hints["Perseus"] == "son of Danae and Jupiter"

    def test_two_peoples_make_no_card(self):
        """Romani, Galli, Romanos: one name is one option, so too few."""
        bank = bank_from_substrate(make_machine(extra_sentence=True), types=["who_is_who"],
                                   count_per_type=3, seed="www-1")
        assert bank["exercises"] == [] and not bank["skipped"]

    def test_skipped_without_entity_layer(self):
        machine = make_machine()
        machine["annotations"] = [a for a in machine["annotations"] if a["layer"] != "entity"]
        bank = bank_from_substrate(machine, types=["who_is_who"], seed="www-2")
        assert bank["skipped"] == {"who_is_who": {"missing": ["entity"], "unlock": "ner"}}
