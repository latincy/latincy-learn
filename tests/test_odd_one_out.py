"""Odd one out — vector-grouped words; model path only (vectors pseudo-layer)."""
from __future__ import annotations
import re

from unittest.mock import MagicMock

from latincy_learn.bank import serialize_exercise, serialize_exercises
from latincy_learn.base import ErrorType
from latincy_learn.data.substrate import bank_from_substrate, read_machine
from latincy_learn.exercises.odd_one_out import OddOneOutExercise
from latincy_learn.generation import (
    ALL_TYPES,
    generate_exercises_from_sentences,
    make_odd_one_out_exercise,
)
from tests.conftest import make_mock_nlp, make_mock_token
from tests.test_substrate import make_machine

# Two clusters in a 3-d toy space: royalty vs water.
VECS = {
    "rex": [1.0, 0.1, 0.0],
    "regina": [0.9, 0.2, 0.0],
    "imperator": [0.8, 0.0, 0.1],
    "aqua": [0.0, 0.1, 1.0],
}
FORMS = {"rex": ["regem", "rex"], "regina": ["reginam"], "imperator": ["imperatoris"], "aqua": ["aquam"]}


def _vector_nlp():
    nlp = MagicMock()
    nlp.vocab.get_vector.side_effect = lambda w: VECS.get(w, [0.0, 0.0, 0.0])
    return nlp


class TestFactory:
    def test_groups_by_vector(self):
        ex = make_odd_one_out_exercise(nlp=_vector_nlp(), forms_by_lemma=FORMS)
        assert ex is not None
        p = ex.present()
        assert set(p["options"]) == {"regem", "reginam", "imperatoris", "aquam"}
        assert ex._odd == "aquam"
        assert ex._anchor in {"regem", "reginam", "imperatoris"}
        assert ex._sims["aquam"] < 0.45 and all(v >= 0.45 for k, v in ex._sims.items() if k != "aquam")

    def test_needs_four_lemmas_with_vectors(self):
        few = {k: v for k, v in FORMS.items() if k != "aqua"}
        assert make_odd_one_out_exercise(nlp=_vector_nlp(), forms_by_lemma=few) is None

    def test_needs_a_far_word(self):
        """Four words all close together: no odd one out."""
        nlp = MagicMock()
        nlp.vocab.get_vector.side_effect = lambda w: [1.0, 0.0, 0.0]
        assert make_odd_one_out_exercise(nlp=nlp, forms_by_lemma=FORMS) is None

    def test_none_without_vectors(self):
        nlp, _, _, _ = read_machine(make_machine())      # SubstrateNLP: vocab is None
        assert make_odd_one_out_exercise(nlp=nlp, forms_by_lemma=FORMS) is None

    def test_falls_back_to_lexicon(self):
        lex = {"regem": "rex", "reginam": "regina", "imperatoris": "imperator", "aquam": "aqua"}
        ex = make_odd_one_out_exercise(nlp=_vector_nlp(), lexicon=lex)
        assert ex is not None and ex._odd == "aquam"

    def test_dispatch_registered(self):
        assert "odd_one_out" in ALL_TYPES
        sent = "regem reginam imperatoris aquam"
        toks = [make_mock_token(f, lemma=l, pos="NOUN", i=i, morph_features={"Case": "Acc"})
                for i, (f, l) in enumerate([("regem", "rex"), ("reginam", "regina"),
                                            ("imperatoris", "imperator"), ("aquam", "aqua")])]
        nlp = make_mock_nlp({sent: toks})
        nlp.vocab.get_vector.side_effect = lambda w: VECS.get(w, [0.0, 0.0, 0.0])
        made = generate_exercises_from_sentences([sent], nlp=nlp, types=["odd_one_out"])
        assert len(made) == 1 and isinstance(made[0], OddOneOutExercise)
        # Only one grouping exists in this passage: asking for 3 must not repeat it.
        made = generate_exercises_from_sentences([sent], nlp=nlp, types=["odd_one_out"], count_per_type=3)
        assert len(made) == 1


class TestExercise:
    def test_evaluate(self):
        ex = make_odd_one_out_exercise(nlp=_vector_nlp(), forms_by_lemma=FORMS)
        assert ex.evaluate("AQUAM").correct
        r = ex.evaluate("regem")
        assert not r.correct and r.error_type == ErrorType.SEMANTICALLY_CLOSE
        assert ex.evaluate("ignis").error_type == ErrorType.UNKNOWN
        assert ex.feedback()["expected"] == "aquam"

    def test_odd_must_be_an_option(self):
        ex = OddOneOutExercise()
        try:
            ex.prepare(words=["a", "b"], odd="c")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


class TestSerialize:
    def test_bank_shape(self):
        ex = make_odd_one_out_exercise(nlp=_vector_nlp(), forms_by_lemma=FORMS)
        d = serialize_exercise(ex, "odd_one_out_001")
        assert d["type"] == "odd_one_out"
        assert d["display"]["options"][d["correct_index"]] == "aquam"
        assert d["correct_answer"] == "aquam"
        assert set(d["metadata"]["sims"]) == set(d["display"]["options"])
        assert re.fullmatch(r"odd_one_out_[0-9a-f]{8}", serialize_exercises([ex])[0]["id"])


class TestSubstrate:
    def test_skipped_no_component_can_unlock(self, capsys):
        bank = bank_from_substrate(make_machine(), types=["odd_one_out"], seed="ooo-1")
        assert bank["exercises"] == []
        assert bank["skipped"] == {"odd_one_out": {"missing": ["vectors"], "unlock": None}}
        err = capsys.readouterr().err
        assert "skipping odd_one_out: substrate lacks vectors" in err and "reader.toml" not in err


def test_single_part_of_speech_group():
    """With pos_by_lemma, the four options share a word class: an adverb is
    not offered as the 'odd' noun (regression from the Perseus smoke build)."""
    vecs = dict(VECS, tamen=[0.0, 0.0, 1.0])
    nlp = MagicMock()
    nlp.vocab.get_vector.side_effect = lambda w: vecs.get(w, [0.0, 0.0, 0.0])
    forms = dict(FORMS, tamen=["tamen"])
    pos = {"rex": "NOUN", "regina": "NOUN", "imperator": "NOUN", "aqua": "NOUN", "tamen": "ADV"}
    for seed in range(10):
        import random
        random.seed(seed)
        ex = make_odd_one_out_exercise(nlp=nlp, forms_by_lemma=forms, pos_by_lemma=pos)
        assert ex is not None and "tamen" not in ex._options
