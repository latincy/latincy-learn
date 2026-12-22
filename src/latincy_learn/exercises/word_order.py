"""Word order: which word stands out of its usual place?

D'Ooge §69 ("pick out those that are … unusually emphatic") and §118
(explain a word order that departs from the normal). A projection of the
syntax layer.

The "usual place" is a modeling claim, stated here so it can be reviewed:
in a clause with both a subject and an object, the object is *marked* when
it precedes the subject (OSV / OVS); and a finite main verb that opens its
sentence ahead of an expressed subject is marked. Nothing else is flagged.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction

#: Kinds of marked order this drill recognizes.
PATTERNS: tuple[str, ...] = ("object_before_subject", "verb_initial")


class WordOrderExercise(Exercise):
    """Click the word that stands in a marked (emphatic) position."""

    TYPE_NAME = "word_order"
    REQUIRED_LAYERS = frozenset({"syntax"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._answer: int = 0
        self._also: tuple[int, ...] = ()
        self._pattern: str = ""

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        answer_idx: int,
        pattern: str,
        also: list[int] | tuple[int, ...] = (),
    ) -> None:
        """``also``: other words showing the same pattern, as right as
        ``answer_idx`` (two fronted objects in one sentence)."""
        if pattern not in PATTERNS:
            raise ValueError(f"unknown pattern {pattern!r}")
        self._tokens = list(tokens)
        self._answer = answer_idx
        self._also = tuple(i for i in dict.fromkeys(also) if i != answer_idx)
        self._pattern = pattern
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "word_order",
            "tokens": list(self._tokens),
            "pattern": self._pattern,
            "instruction": instruction("word_order"),
        }

    def evaluate(self, answer: Any) -> ExerciseResult:  # type: ignore[override]
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        if isinstance(answer, int) or str(answer).strip().isdigit():
            idx = int(answer)
        else:
            low = str(answer).strip().lower()
            hits = [i for i, t in enumerate(self._tokens) if t.lower() == low]
            idx = next((i for i in hits if i in (self._answer, *self._also)), hits[0] if hits else -1)
        correct = idx in (self._answer, *self._also)
        self._result = ExerciseResult(
            correct=correct,
            expected=self._tokens[self._answer],
            received=self._tokens[idx] if 0 <= idx < len(self._tokens) else str(answer),
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"pattern": self._pattern},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self._result.expected}", "correct": False,
                "expected": self._result.expected, "pattern": self._pattern}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {
            "tokens": presentation["tokens"],
            "instruction": presentation.get("instruction", ""),
        }
        base["correct_index"] = self._answer
        if self._also:
            base["correct_indices"] = sorted((self._answer, *self._also))
        base["correct_answer"] = self._tokens[self._answer]
        base["metadata"] = {"pattern": self._pattern}
        return base
