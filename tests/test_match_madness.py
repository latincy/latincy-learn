"""Tests for MatchMadnessExercise — timed vocabulary matching."""
from __future__ import annotations

import time

import pytest

from latincy_learn.exercises.match_madness import MatchMadnessExercise


SMALL_LEXICON = {
    "aqua": "water",
    "terra": "earth",
    "ignis": "fire",
    "aer": "air",
    "rex": "king",
}


class TestMatchMadnessLifecycle:
    def test_prepare_and_present(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=10.0)
        ex.prepare(num_pairs=3)
        pres = ex.present()

        assert pres["type"] == "match_madness"
        assert len(pres["l2_column"]) == 3
        assert len(pres["l1_column"]) == 3
        assert pres["time_limit"] == 10.0

    def test_correct_answer(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=60.0)
        ex.prepare(num_pairs=3)
        pres = ex.present()

        # Build correct answer
        l2_col = pres["l2_column"]
        answer = ",".join(f"{w}:{SMALL_LEXICON[w]}" for w in l2_col)

        result = ex.evaluate(answer)
        assert result.correct is True
        assert result.detail["correct_count"] == 3
        assert result.detail["accuracy"] == 1.0
        assert result.detail["over_time"] is False

    def test_wrong_answer(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=60.0)
        ex.prepare(num_pairs=3)
        pres = ex.present()

        # All wrong
        l2_col = pres["l2_column"]
        answer = ",".join(f"{w}:wrong" for w in l2_col)

        result = ex.evaluate(answer)
        assert result.correct is False
        assert result.detail["correct_count"] == 0

    def test_not_prepared_raises(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON)
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.present()

    def test_insufficient_pairs_raises(self):
        tiny = {"aqua": "water"}
        ex = MatchMadnessExercise(lexicon=tiny)
        with pytest.raises(ValueError, match="Need at least"):
            ex.prepare(num_pairs=4)


def test_glosses_with_commas_are_graded_whole():
    lexicon = {"fidum": "faithful, loyal", "iter": "journey", "mox": "soon, next (time/position)"}
    ex = MatchMadnessExercise(lexicon=lexicon, time_limit=10.0)
    ex.prepare(num_pairs=3)
    ex.present()
    result = ex.evaluate(",".join(f"{f}:{g}" for f, g in lexicon.items()))
    assert result.correct is True and result.detail["correct_count"] == 3


class TestMatchMadnessTiming:
    def test_time_bonus_fast(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=60.0)
        ex.prepare(num_pairs=3)
        ex.present()

        # Answer immediately — time bonus should be close to 1.0
        l2_col = [p[0] for p in ex._pairs]
        answer = ",".join(f"{w}:{SMALL_LEXICON[w]}" for w in l2_col)
        result = ex.evaluate(answer)

        assert result.detail["time_bonus"] >= 0.95
        assert result.detail["score"] >= 0.95

    def test_over_time_flag(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=0.01)
        ex.prepare(num_pairs=3)
        ex.present()
        time.sleep(0.02)

        l2_col = [p[0] for p in ex._pairs]
        answer = ",".join(f"{w}:{SMALL_LEXICON[w]}" for w in l2_col)
        result = ex.evaluate(answer)

        assert result.detail["over_time"] is True
        assert result.correct is False  # Over time = not correct


class TestMatchMadnessFeedback:
    def test_correct_feedback(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=60.0)
        ex.prepare(num_pairs=3)
        ex.present()

        l2_col = [p[0] for p in ex._pairs]
        answer = ",".join(f"{w}:{SMALL_LEXICON[w]}" for w in l2_col)
        ex.evaluate(answer)
        fb = ex.feedback()

        assert fb["correct"] is True
        assert "score" in fb

    def test_wrong_feedback_shows_pairs(self):
        ex = MatchMadnessExercise(lexicon=SMALL_LEXICON, time_limit=60.0)
        ex.prepare(num_pairs=3)
        ex.present()

        l2_col = [p[0] for p in ex._pairs]
        answer = ",".join(f"{w}:wrong" for w in l2_col)
        ex.evaluate(answer)
        fb = ex.feedback()

        assert fb["correct"] is False
        assert "correct_pairs" in fb
