"""Odd one out: three words from the passage that are close in vector space
and one that is far — the learner spots the outsider.

A projection of the model's word vectors (``vectors`` pseudo-layer): the
grouping is computed from embeddings at generation time, so this type needs
the model path (a stamped substrate carries no vectors and skips it).
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction


class OddOneOutExercise(Exercise):
    """Four options; one does not belong with the other three."""

    REQUIRED_LAYERS = frozenset({"vectors"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._options: list[str] = []
        self._odd: str = ""
        self._anchor: str = ""
        self._sims: dict[str, float] = {}

    def prepare(  # type: ignore[override]
        self,
        words: list[str],
        odd: str,
        anchor: str = "",
        sims: dict[str, float] | None = None,
    ) -> None:
        """``words`` are the options (already shuffled, ``odd`` among them);
        ``sims`` maps each option to its cosine similarity with ``anchor``."""
        if odd not in words:
            raise ValueError("odd word must be one of the options")
        self._options = list(words)
        self._odd = odd
        self._anchor = anchor
        self._sims = dict(sims or {})
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "odd_one_out",
            "options": list(self._options),
            "instruction": instruction("odd_one_out"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        correct = received.lower() == self._odd.lower()
        if correct:
            error_type = ErrorType.CORRECT
        elif received.lower() in {o.lower() for o in self._options}:
            error_type = ErrorType.SEMANTICALLY_CLOSE   # picked one of the group
        else:
            error_type = ErrorType.UNKNOWN
        self._result = ExerciseResult(
            correct=correct,
            expected=self._odd,
            received=received,
            error_type=error_type,
            detail={"anchor": self._anchor, "sims": dict(self._sims)},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {
            "message": f"Expected: {self._odd}",
            "correct": False,
            "error_type": self._result.error_type.value,
            "expected": self._odd,
        }
