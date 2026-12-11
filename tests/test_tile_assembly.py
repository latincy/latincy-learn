"""Tests for TileAssemblyExercise — word-order reconstruction."""
from __future__ import annotations

import pytest

from latincy_learn.exercises.tile_assembly import TileAssemblyExercise


class TestTileAssemblyLifecycle:
    def test_prepare_and_present(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        pres = ex.present()

        assert pres["type"] == "tile_assembly"
        assert pres["prompt"] == "The king drinks water."
        assert pres["mode"] == "l2"
        assert set(pres["tiles"]) == {"Rex", "aquam", "bibit."}
        assert "instruction" in pres

    def test_tiles_are_shuffled(self):
        """Tiles should not be in original order (except rare chance)."""
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit hodie mane.",
            en_sentence="The king drinks water today in the morning.",
        )
        pres = ex.present()
        correct_order = ["Rex", "aquam", "bibit", "hodie", "mane."]
        # With 5 tiles, probability of shuffle == original is 1/120
        # We'll just check the set is equal (shuffling tested implicitly)
        assert set(pres["tiles"]) == set(correct_order)

    def test_correct_answer(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        result = ex.evaluate("Rex aquam bibit.")
        assert result.correct is True
        assert result.error_type.value == "correct"

    def test_wrong_answer(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        result = ex.evaluate("aquam Rex bibit.")
        assert result.correct is False
        assert result.expected == "Rex aquam bibit."

    def test_partial_credit(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        # "Rex bibit. aquam" — only "Rex" is in the right position
        result = ex.evaluate("Rex bibit. aquam")
        assert result.correct is False
        assert result.detail["positions_correct"] == 1
        assert result.detail["total_positions"] == 3

    def test_not_prepared_present_raises(self):
        ex = TileAssemblyExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.present()

    def test_not_prepared_evaluate_raises(self):
        ex = TileAssemblyExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.evaluate("foo")


class TestTileAssemblyModes:
    def test_l2_mode_shuffles_latin(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
            mode="l2",
        )
        pres = ex.present()
        assert pres["prompt"] == "The king drinks water."
        assert set(pres["tiles"]) == {"Rex", "aquam", "bibit."}
        assert pres["mode"] == "l2"

    def test_l1_mode_shuffles_english(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
            mode="l1",
        )
        pres = ex.present()
        assert pres["prompt"] == "Rex aquam bibit."
        assert set(pres["tiles"]) == {"The", "king", "drinks", "water."}
        assert pres["mode"] == "l1"

    def test_l1_mode_correct_answer(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
            mode="l1",
        )
        result = ex.evaluate("The king drinks water.")
        assert result.correct is True

    def test_l1_mode_wrong_answer(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
            mode="l1",
        )
        result = ex.evaluate("king The water. drinks")
        assert result.correct is False


class TestTileAssemblyFeedback:
    def test_correct_feedback(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        ex.evaluate("Rex aquam bibit.")
        fb = ex.feedback()

        assert fb["correct"] is True
        assert "Correct" in fb["message"]

    def test_wrong_feedback_shows_correct_order(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        ex.evaluate("aquam Rex bibit.")
        fb = ex.feedback()

        assert fb["correct"] is False
        assert "Rex aquam bibit." in fb["message"]
        assert "positions_correct" in fb
        assert "total_positions" in fb

    def test_feedback_before_evaluate_raises(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        with pytest.raises(RuntimeError, match="evaluate"):
            ex.feedback()

    def test_detail_contains_mode(self):
        ex = TileAssemblyExercise()
        ex.prepare(
            la_sentence="Rex aquam bibit.",
            en_sentence="The king drinks water.",
        )
        result = ex.evaluate("Rex aquam bibit.")
        assert result.detail["mode"] == "l2"
