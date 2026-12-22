"""Recall: read the sentence, it disappears, write it back from memory.

A New Latin Primer's foreword: form and usage are learned "from repetitious
reading, dictation, and imitation" — first accurate reproduction of Latin
already understood, then pattern dictation. True dictation needs audio
(text-to-speech, not yet available); this is its text-only stand-in, the
"pattern dictation" step done from memory. Graded word by word on folded
spelling (macrons, i/j, u/v, case and punctuation ignored), so the feedback
shows exactly which words were dropped, changed, or misordered.

Needs only the text: no annotation layer.
"""
from __future__ import annotations

import difflib
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.display import join_tokens
from latincy_learn.text import fold


def words_of(text: str | list[str]) -> list[str]:
    """Content words (punctuation dropped) of a string or token list."""
    toks = text.split() if isinstance(text, str) else list(text)
    out = []
    for t in toks:
        w = "".join(c for c in t if c.isalnum())
        if w:
            out.append(w)
    return out


def align(expected: list[str], given: list[str]) -> list[dict[str, Any]]:
    """Word-level alignment: ``[{"op": "equal"|"replace"|"delete"|"insert",
    "expected": [...], "given": [...]}]`` on folded words."""
    sm = difflib.SequenceMatcher(a=[fold(w) for w in expected], b=[fold(w) for w in given], autojunk=False)
    return [
        {"op": op, "expected": expected[i1:i2], "given": given[j1:j2]}
        for op, i1, i2, j1, j2 in sm.get_opcodes()
    ]


class RecallExercise(Exercise):
    """Reproduce a sentence after a timed look."""

    TYPE_NAME = "recall"
    REQUIRED_LAYERS: frozenset[str] = frozenset()

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._seconds: float = 0.0

    def prepare(self, tokens: list[str], study_seconds: float | None = None) -> None:  # type: ignore[override]
        self._tokens = list(tokens)
        n = len(words_of(self._tokens))
        if n < 2:
            raise ValueError("a recall sentence needs at least two words")
        # Reading time grows with length: ~0.6 s a word plus a floor.
        self._seconds = float(study_seconds) if study_seconds else round(3 + 0.6 * n, 1)
        self._prepared = True

    @property
    def answer(self) -> str:
        return join_tokens(self._tokens)

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "recall",
            "tokens": list(self._tokens),
            "study_seconds": self._seconds,
            "instruction": instruction("recall"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        expected, given = words_of(self._tokens), words_of(str(answer))
        ops = align(expected, given)
        right = sum(len(o["expected"]) for o in ops if o["op"] == "equal")
        correct = right == len(expected) == len(given)
        self._result = ExerciseResult(
            correct=correct, expected=self.answer, received=str(answer),
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"alignment": ops, "words_right": right, "words_expected": len(expected)},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self.answer}", "correct": False,
                "alignment": self._result.detail["alignment"],
                "score": f'{self._result.detail["words_right"]}/{self._result.detail["words_expected"]}'}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in ("tokens", "study_seconds", "instruction")}
        base["correct_answer"] = self.answer
        base["words"] = words_of(self._tokens)
        base["metadata"] = {"n_words": len(base["words"])}
        return base
