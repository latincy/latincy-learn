"""Tests for TranslationMatchExercise — pick the correct English translation."""
from __future__ import annotations

import pytest

from latincy_learn.exercises.translation_match import TranslationMatchExercise


class TestTranslationMatchLifecycle:
    def test_prepare_and_present(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=[
                "The soldier fights.",
                "The poet sings songs.",
                "The farmer plows the field.",
            ],
        )
        pres = ex.present()

        assert pres["type"] == "translation_match"
        assert pres["sentence"] == "Rex aquam bibit."
        assert len(pres["options"]) == 4
        assert "The king drinks water." in pres["options"]
        assert "instruction" in pres

    def test_correct_answer(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        result = ex.evaluate("The king drinks water.")
        assert result.correct is True
        assert result.error_type.value == "correct"

    def test_correct_case_insensitive(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        result = ex.evaluate("the king drinks water.")
        assert result.correct is True

    def test_wrong_answer(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        result = ex.evaluate("A")
        assert result.correct is False
        assert result.expected == "The king drinks water."

    def test_options_shuffled(self):
        """Correct answer should be among options (shuffled)."""
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        pres = ex.present()
        assert "The king drinks water." in pres["options"]
        assert len(pres["options"]) == 4

    def test_correct_always_in_options(self):
        """The correct answer must always appear in options."""
        for _ in range(10):
            ex = TranslationMatchExercise()
            ex.prepare(
                la_sentence="Rex aquam bibit.",
                en_correct="The king drinks water.",
                en_distractors=["A", "B", "C"],
            )
            pres = ex.present()
            assert "The king drinks water." in pres["options"]

    def test_not_prepared_present_raises(self):
        ex = TranslationMatchExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.present()

    def test_not_prepared_evaluate_raises(self):
        ex = TranslationMatchExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.evaluate("foo")


class TestTranslationMatchFeedback:
    def test_correct_feedback(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        ex.evaluate("The king drinks water.")
        fb = ex.feedback()

        assert fb["correct"] is True
        assert "Correct" in fb["message"]

    def test_wrong_feedback_shows_translation(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        ex.evaluate("A")
        fb = ex.feedback()

        assert fb["correct"] is False
        assert "The king drinks water." in fb["message"]

    def test_feedback_before_evaluate_raises(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        with pytest.raises(RuntimeError, match="evaluate"):
            ex.feedback()

    def test_detail_contains_num_options(self):
        ex = TranslationMatchExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_correct="The king drinks water.",
            en_distractors=["A", "B", "C"],
        )
        result = ex.evaluate("The king drinks water.")
        assert result.detail["num_options"] == 4
