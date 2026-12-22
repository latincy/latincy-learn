"""Ending cloze: the stem stands, the ending is missing — and must agree.

Initium §§I, II, IV, VI, VIII "Adde partes vocabulorum omissas"; Ora
Maritima p. 118 "Make the Adjective agree with its Noun in Gender, as well
as in Number and Case". Targets are attributive adjectives (``amod``) so the
noun they modify fixes the one right ending: a bare noun ending would often
have two grammatical answers (``bell-a`` / ``bell-um``), which is no drill.
Endings come from the adjective's paradigm (latincy-lexicon) or, without it,
a first/second-declension table; distractors are endings that do *not*
agree.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold


def _strip_hyphen(s: str) -> str:
    return str(s).strip().lstrip("-‑–")


class EndingClozeExercise(Exercise):
    """Choose the ending that makes the adjective agree with its noun."""

    TYPE_NAME = "ending_cloze"
    REQUIRED_LAYERS = frozenset({"morph", "lemma", "syntax"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._target: int = 0
        self._head: int = 0
        self._stem: str = ""
        self._ending: str = ""
        self._options: list[str] = []
        self._agreement: dict[str, str] = {}

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        target_idx: int,
        head_idx: int,
        stem: str,
        ending: str,
        options: list[str],
        agreement: dict[str, str] | None = None,
    ) -> None:
        if fold(stem + ending) != fold(tokens[target_idx]):
            raise ValueError("stem + ending must spell the target")
        self._tokens = list(tokens)
        self._target, self._head = target_idx, head_idx
        self._stem, self._ending = stem, ending
        self._options = [_strip_hyphen(o) for o in options]
        if ending not in self._options:
            raise ValueError("ending must be among the options")
        self._agreement = dict(agreement or {})
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        shown = list(self._tokens)
        shown[self._target] = f"{self._stem}___"
        return {
            "type": "ending_cloze",
            "tokens": shown,
            "target_index": self._target,
            "head_index": self._head,
            "options": [f"-{o}" for o in self._options],
            "instruction": instruction("ending_cloze"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = _strip_hyphen(answer)
        correct = fold(received) == fold(self._ending)
        self._result = ExerciseResult(
            correct=correct, expected=f"-{self._ending}", received=f"-{received}",
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"agreement": dict(self._agreement), "head": self._tokens[self._head]},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self._result.expected}", "correct": False,
                "agreement": dict(self._agreement)}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in
                           ("tokens", "target_index", "head_index", "options", "instruction")}
        base["correct_answer"] = f"-{self._ending}"
        base["metadata"] = {"stem": self._stem, "form": self._tokens[self._target],
                            "head": self._tokens[self._head], "agreement": dict(self._agreement)}
        return base
