"""Sentence tiles: read a sentence, then rebuild it from shuffled word tiles.

The Latin-only half of tile assembly (``tile_assembly`` reconstructs a
sentence from its English and stays blocked on aligned translations). Latin
word order is free, so a scramble alone has no single right answer: here the
sentence is shown first and hidden after a study time, and the answer is the
author's order — a memory-and-reading drill in the line of Initium §II
"sine libris respondete" and the Primer's imitation exercises, not a
grammar puzzle.

Needs only tokens: no annotation layer, no model.
"""
from __future__ import annotations

import random
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.exercises.recall import words_of
from latincy_learn.text import fold


def study_seconds(n_words: int) -> int:
    """Study time before the sentence hides (memory mode's rule)."""
    return round(3 + 0.6 * n_words)


class SentenceTilesExercise(Exercise):
    """Rebuild a just-read sentence from its words, in the author's order."""

    TYPE_NAME = "sentence_tiles"
    REQUIRED_LAYERS: frozenset[str] = frozenset()

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._words: list[str] = []
        self._tiles: list[str] = []

    def prepare(self, tokens: list[str], lower_first: bool = False) -> None:  # type: ignore[override]
        """``tokens``: the sentence, one entry per written word (an enclitic
        on its word) and per punctuation mark. ``lower_first``: the first
        word's tile without its sentence capital (not for a name)."""
        words = words_of(tokens)
        if len(words) < 2 or len({fold(w) for w in words}) < 2:
            raise ValueError("need at least two different words")
        self._tokens = list(tokens)
        self._words = words
        tiles = list(words)
        if lower_first:
            tiles[0] = tiles[0][:1].lower() + tiles[0][1:]
        for _ in range(20):
            random.shuffle(tiles)
            if [fold(t) for t in tiles] != [fold(w) for w in words]:
                break
        self._tiles = tiles
        self._prepared = True

    @property
    def answer(self) -> str:
        return " ".join(self._words)

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "sentence_tiles",
            "tokens": list(self._tokens),
            "tiles": list(self._tiles),
            "study_seconds": study_seconds(len(self._words)),
            "instruction": instruction("sentence_tiles"),
        }

    def evaluate(self, answer: str | list[str]) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        given = [fold(w) for w in words_of(answer)]
        expected = [fold(w) for w in self._words]
        correct = given == expected
        in_place = sum(1 for g, e in zip(given, expected) if g == e)
        self._result = ExerciseResult(
            correct=correct, expected=self.answer,
            received=answer if isinstance(answer, str) else " ".join(answer),
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"in_place": in_place, "total": len(expected)},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self.answer}", "correct": False, **self._result.detail}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in ("tokens", "tiles", "study_seconds", "instruction")}
        base["correct_answer"] = self.answer
        base["words"] = list(self._words)
        return base
