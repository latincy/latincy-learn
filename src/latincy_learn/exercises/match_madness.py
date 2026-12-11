"""Timed column matching exercise — "Match Madness" mode."""
from __future__ import annotations

import random
import time
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.exercises.column_match import STARTER_LEXICON


class MatchMadnessExercise(Exercise):
    """Timed L2-L1 vocabulary matching — speed + accuracy scoring.

    Same matching mechanics as ColumnMatchExercise but with a configurable
    time limit. Scoring rewards both accuracy and speed.
    """

    REQUIRED_LAYERS = frozenset({"lemma"})

    def __init__(
        self,
        nlp: Any = None,
        lexicon: dict[str, str] | None = None,
        time_limit: float = 30.0,
        instruction: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self.lexicon = lexicon or STARTER_LEXICON
        self.time_limit = time_limit
        self.instruction = instruction or "Match each Latin word to its English translation."
        self._pairs: list[tuple[str, str]] = []
        self._shuffled_l1: list[str] = []
        self._num_pairs: int = 4
        self._start_time: float = 0.0

    def prepare(  # type: ignore[override]
        self,
        num_pairs: int = 4,
        word_list: list[str] | None = None,
    ) -> None:
        self._num_pairs = num_pairs

        if word_list:
            available = [
                (w, self.lexicon[w]) for w in word_list if w in self.lexicon
            ]
        else:
            available = list(self.lexicon.items())

        if len(available) < num_pairs:
            raise ValueError(
                f"Need at least {num_pairs} pairs, got {len(available)}"
            )

        self._pairs = random.sample(available, num_pairs)
        self._shuffled_l1 = [p[1] for p in self._pairs]
        random.shuffle(self._shuffled_l1)
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        self._start_time = time.time()
        return {
            "type": "match_madness",
            "l2_column": [p[0] for p in self._pairs],
            "l1_column": self._shuffled_l1,
            "time_limit": self.time_limit,
            "instruction": self.instruction,
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        """Evaluate answer as 'l2:l1,l2:l1,...' pairs.

        Scoring: accuracy percentage * time bonus.
        Time bonus = 1.0 if under half the limit, scales down to 0.5 at limit.
        """
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        elapsed = time.time() - self._start_time if self._start_time else 0.0

        expected_map = {p[0].lower(): p[1].lower() for p in self._pairs}

        answer_pairs: dict[str, str] = {}
        for pair in answer.split(","):
            parts = pair.strip().split(":")
            if len(parts) == 2:
                answer_pairs[parts[0].strip().lower()] = parts[1].strip().lower()

        correct_count = sum(
            1 for k, v in answer_pairs.items() if expected_map.get(k) == v
        )
        total = len(self._pairs)
        all_correct = correct_count == total

        # Time bonus: 1.0 if fast, tapering to 0.5 at limit
        if self.time_limit > 0 and elapsed > 0:
            time_ratio = min(elapsed / self.time_limit, 1.0)
            time_bonus = 1.0 - (0.5 * time_ratio)
        else:
            time_bonus = 1.0

        accuracy = correct_count / total if total > 0 else 0.0
        score = accuracy * time_bonus
        over_time = elapsed > self.time_limit

        expected_str = ",".join(f"{p[0]}:{p[1]}" for p in self._pairs)

        self._result = ExerciseResult(
            correct=all_correct and not over_time,
            expected=expected_str,
            received=answer,
            error_type=ErrorType.CORRECT if all_correct else ErrorType.UNKNOWN,
            detail={
                "correct_count": correct_count,
                "total": total,
                "accuracy": accuracy,
                "elapsed": round(elapsed, 2),
                "time_limit": self.time_limit,
                "time_bonus": round(time_bonus, 2),
                "score": round(score, 2),
                "over_time": over_time,
            },
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        detail = self._result.detail
        if self._result.correct:
            return {
                "message": f"All matched correctly in {detail['elapsed']:.1f}s!",
                "correct": True,
                "score": detail["score"],
            }
        parts = []
        if detail["correct_count"] < detail["total"]:
            parts.append(
                f"You got {detail['correct_count']}/{detail['total']} correct."
            )
        if detail["over_time"]:
            parts.append(f"Over time limit ({detail['elapsed']:.1f}s / {detail['time_limit']:.0f}s).")
        return {
            "message": " ".join(parts),
            "correct": False,
            "correct_pairs": {p[0]: p[1] for p in self._pairs},
            "score": detail["score"],
        }
