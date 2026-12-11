"""Tile assembly exercise — rearrange shuffled word tiles into correct order."""
from __future__ import annotations

import random
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult


class TileAssemblyExercise(Exercise):
    """Rearrange shuffled word tiles into the correct sentence order.

    Two modes:
    - L2 (default): Show English translation, shuffle Latin words.
    - L1: Show Latin sentence, shuffle English words.

    Example (L2 mode):
        Prompt: "The king drinks water."
        Tiles: ["bibit", "rex", "aquam"]  (shuffled)
        Correct: "rex aquam bibit"
    """

    REQUIRED_LAYERS = frozenset({"parallel"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._prompt: str = ""
        self._tiles: list[str] = []
        self._correct_order: list[str] = []
        self._mode: str = "l2"

    def prepare(  # type: ignore[override]
        self,
        la_sentence: str,
        en_sentence: str,
        mode: str = "l2",
    ) -> None:
        """Prepare the exercise.

        Args:
            la_sentence: Latin sentence.
            en_sentence: English translation.
            mode: "l2" (reconstruct Latin) or "l1" (reconstruct English).
        """
        self._mode = mode

        if mode == "l2":
            self._prompt = en_sentence
            self._correct_order = la_sentence.split()
        else:
            self._prompt = la_sentence
            self._correct_order = en_sentence.split()

        # Shuffle tiles — ensure they differ from correct order
        self._tiles = list(self._correct_order)
        for _ in range(20):
            random.shuffle(self._tiles)
            if self._tiles != self._correct_order:
                break

        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        instruction = (
            "Arrange the tiles into the correct Latin sentence."
            if self._mode == "l2"
            else "Arrange the tiles into the correct English sentence."
        )

        return {
            "type": "tile_assembly",
            "prompt": self._prompt,
            "tiles": list(self._tiles),
            "mode": self._mode,
            "instruction": instruction,
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        expected = " ".join(self._correct_order)
        answer_words = answer.strip().split()

        correct = answer_words == self._correct_order

        # Count positions where the word matches
        positions_correct = sum(
            1 for a, e in zip(answer_words, self._correct_order) if a == e
        )

        error_type = ErrorType.CORRECT if correct else ErrorType.UNKNOWN

        self._result = ExerciseResult(
            correct=correct,
            expected=expected,
            received=answer.strip(),
            error_type=error_type,
            detail={
                "positions_correct": positions_correct,
                "total_positions": len(self._correct_order),
                "mode": self._mode,
            },
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")

        if self._result.correct:
            return {
                "message": "Correct!",
                "correct": True,
            }

        return {
            "message": f"The correct order is: {self._result.expected}",
            "correct": False,
            "positions_correct": self._result.detail["positions_correct"],
            "total_positions": self._result.detail["total_positions"],
        }
