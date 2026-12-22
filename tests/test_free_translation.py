"""Tests for FreeTranslationExercise — gloss-to-Latin free response."""
from __future__ import annotations

import pytest

from latincy_learn.exercises.free_translation import FreeTranslationExercise


class TestFreeTranslationLifecycle:
    def test_prepare_and_present(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,  # aquam
            glosses=["water"],
        )
        pres = ex.present()

        assert pres["type"] == "free_translation"
        assert "[water]" in pres["sentence"]
        assert "aquam" not in pres["sentence"]
        assert pres["glosses"] == ["water"]

    def test_correct_answer(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
        )
        result = ex.evaluate("aquam")

        assert result.correct is True
        assert result.error_type.value == "correct"

    def test_correct_case_insensitive(self):
        sentence = "Rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
        )
        result = ex.evaluate("Aquam")

        assert result.correct is True

    def test_wrong_answer(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
        )
        result = ex.evaluate("terram")

        assert result.correct is False
        assert result.expected == "aquam"

    def test_not_prepared_present_raises(self):
        ex = FreeTranslationExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.present()

    def test_not_prepared_evaluate_raises(self):
        ex = FreeTranslationExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.evaluate("aquam")

    def test_multiple_glosses_display(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water", "liquid"],
        )
        pres = ex.present()

        assert "[water / liquid]" in pres["sentence"]

    def test_three_gloss_limit_in_display(self):
        sentence = "rex agit rem bene."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["drive", "do", "act", "lead"],
        )
        pres = ex.present()

        # Only first 3 glosses shown in display
        assert "[drive / do / act]" in pres["sentence"]
        # But all glosses in the data
        assert pres["glosses"] == ["drive", "do", "act", "lead"]


class TestFreeTranslationFeedback:
    def test_correct_feedback(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
        )
        ex.evaluate("aquam")
        fb = ex.feedback()

        assert fb["correct"] is True
        assert fb["glosses"] == ["water"]

    def test_wrong_feedback_shows_expected(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
        )
        ex.evaluate("terram")
        fb = ex.feedback()

        assert fb["correct"] is False
        assert "aquam" in fb["message"]
        assert fb["glosses"] == ["water"]

    def test_feedback_before_evaluate_raises(self):
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence="rex aquam bibit hodie.",
            target_idx=1,
            glosses=["water"],
        )
        with pytest.raises(RuntimeError, match="evaluate"):
            ex.feedback()


class TestFreeTranslationDetail:
    def test_detail_contains_glosses(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
            target_lemma="aqua",
        )
        result = ex.evaluate("aquam")

        assert result.detail["glosses"] == ["water"]
        assert result.detail["target_lemma"] == "aqua"

    def test_target_lemma_from_prepare(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
            target_lemma="aqua",
        )
        result = ex.evaluate("terram")

        assert result.detail["target_lemma"] == "aqua"

    def test_error_type_unknown_without_nlp(self):
        sentence = "rex aquam bibit hodie."
        ex = FreeTranslationExercise()
        ex.prepare(
            sentence=sentence,
            target_idx=1,
            glosses=["water"],
        )
        result = ex.evaluate("terram")

        assert result.correct is False
        assert result.error_type.value == "unknown"


def test_passage_glosses_without_vocab_data():
    """The gloss layer alone is enough (REQUIRED_LAYERS == {gloss})."""
    from latincy_learn.data.substrate import bank_from_substrate
    from tests.test_substrate import make_machine

    bank = bank_from_substrate(make_machine(), types=["free_translation"], count_per_type=2, seed="ft-1")
    assert bank["exercise_count"] >= 1 and not bank["skipped"]
    ex = bank["exercises"][0]
    assert "[" in ex["display"]["sentence"] and ex["correct_answer"] in ("Amicitia", "rebus", "manet", "bella", "gerebant", "vera", "adversis", "magna")
