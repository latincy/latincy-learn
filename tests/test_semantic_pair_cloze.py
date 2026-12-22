"""Tests for SemanticPairClozeExercise — collocation-based paired cloze."""
from __future__ import annotations

import pytest

from latincy_learn.exercises.semantic_pair_cloze import SemanticPairClozeExercise


class TestSemanticPairClozeLifecycle:
    def test_prepare_and_present(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,  # rex
            target_b_idx=2,  # urbem
            options_a=["rex", "dux", "miles"],
            options_b=["urbem", "agrum", "silvam"],
            ppmi_score=5.0,
        )
        pres = ex.present()

        assert pres["type"] == "semantic_pair_cloze"
        assert "___A___" in pres["sentence"]
        assert "___B___" in pres["sentence"]
        assert len(pres["options_a"]) == 3
        assert len(pres["options_b"]) == 3

    def test_correct_answer(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
            options_a=["rex", "dux"],
            options_b=["urbem", "agrum"],
        )
        result = ex.evaluate("rex|urbem")

        assert result.correct is True
        assert result.error_type.value == "correct"

    def test_wrong_answer(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
            options_a=["rex", "dux"],
            options_b=["urbem", "agrum"],
        )
        result = ex.evaluate("dux|agrum")

        assert result.correct is False
        assert result.detail["correct_a"] is False
        assert result.detail["correct_b"] is False

    def test_half_correct_is_semantically_close(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
            options_a=["rex", "dux"],
            options_b=["urbem", "agrum"],
        )
        result = ex.evaluate("rex|agrum")

        assert result.correct is False
        assert result.detail["correct_a"] is True
        assert result.detail["correct_b"] is False
        assert result.error_type.value == "semantically_close"

    def test_not_prepared_raises(self):
        ex = SemanticPairClozeExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.present()


class TestSemanticPairClozeFeedback:
    def test_correct_feedback(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
            ppmi_score=7.5,
        )
        ex.evaluate("rex|urbem")
        fb = ex.feedback()

        assert fb["correct"] is True
        assert fb["ppmi"] == 7.5

    def test_wrong_feedback_shows_expected(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
        )
        ex.evaluate("dux|agrum")
        fb = ex.feedback()

        assert fb["correct"] is False
        assert fb["correct_a"] == "rex"
        assert fb["correct_b"] == "urbem"

    def test_feedback_before_evaluate_raises(self):
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence="rex magnam urbem regit bene.",
            target_a_idx=0,
            target_b_idx=2,
        )
        with pytest.raises(RuntimeError, match="evaluate"):
            ex.feedback()


class TestSemanticPairClozeOptions:
    def test_correct_answer_always_in_options(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
            options_a=["dux", "miles"],  # rex not included
            options_b=["agrum"],  # urbem not included
        )
        pres = ex.present()

        # Correct answers should be auto-added
        assert "rex" in pres["options_a"]
        assert "urbem" in pres["options_b"]

    def test_ppmi_in_detail(self):
        sentence = "rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
            ppmi_score=8.3,
        )
        result = ex.evaluate("rex|urbem")
        assert result.detail["ppmi_score"] == 8.3

    def test_case_insensitive_evaluation(self):
        sentence = "Rex magnam urbem regit bene."
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence=sentence,
            target_a_idx=0,
            target_b_idx=2,
        )
        result = ex.evaluate("rex|Urbem")
        assert result.correct is True
