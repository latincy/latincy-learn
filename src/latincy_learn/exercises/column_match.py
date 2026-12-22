"""Column matching exercise for L2-L1 vocabulary."""
from __future__ import annotations

import random
import re
from collections.abc import Iterable
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult

STARTER_LEXICON: dict[str, str] = {
    "aqua": "water",
    "terra": "earth",
    "ignis": "fire",
    "aer": "air",
    "rex": "king",
    "regina": "queen",
    "bellum": "war",
    "pax": "peace",
    "amor": "love",
    "mors": "death",
    "vita": "life",
    "urbs": "city",
    "ager": "field",
    "via": "road",
    "navis": "ship",
    "miles": "soldier",
    "dux": "leader",
    "caput": "head",
    "manus": "hand",
    "corpus": "body",
    "animus": "mind",
    "tempus": "time",
    "nomen": "name",
    "verbum": "word",
    "domus": "house",
    "puer": "boy",
    "puella": "girl",
    "vir": "man",
    "femina": "woman",
    "deus": "god",
    "caelum": "sky",
    "mare": "sea",
    "mons": "mountain",
    "flumen": "river",
    "silva": "forest",
    "lux": "light",
}


def parse_pairs(answer: str, forms: Iterable[str]) -> dict[str, str]:
    """Read an ``"l2:l1,l2:l1,..."`` answer into ``{l2: l1}``, lower-cased.

    A target may hold commas or colons itself (the gloss "water, sea"): an
    entry starts only where one of the exercise's own ``forms`` is followed
    by ``:``, so the text up to the next such start is one target.
    """
    keys = sorted({f.lower() for f in forms}, key=len, reverse=True)
    if not keys:
        return {}
    starts = re.compile(r"(?:^|,)\s*(" + "|".join(map(re.escape, keys)) + r")\s*:", re.IGNORECASE)
    found = list(starts.finditer(answer))
    out: dict[str, str] = {}
    for here, after in zip(found, found[1:] + [None]):
        end = after.start() if after is not None else len(answer)
        out[here.group(1).lower()] = answer[here.end():end].strip().lower()
    return out


class ColumnMatchExercise(Exercise):
    """L2-L1 vocabulary matching with vector-separated pair selection."""

    REQUIRED_LAYERS = frozenset({"lemma"})

    def __init__(
        self,
        nlp: Any = None,
        lexicon: dict[str, str] | None = None,
        instruction: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self.lexicon = lexicon or STARTER_LEXICON
        self.instruction = instruction or "Match each Latin word to its English translation."
        self._pairs: list[tuple[str, str]] = []
        self._shuffled_l1: list[str] = []
        self._num_pairs: int = 4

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
        return {
            "type": "column_match",
            "l2_column": [p[0] for p in self._pairs],
            "l1_column": self._shuffled_l1,
            "instruction": self.instruction,
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        """Evaluate answer as 'l2:l1,l2:l1,...' pairs."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        expected_map = {p[0].lower(): p[1].lower() for p in self._pairs}

        answer_pairs = parse_pairs(answer, (p[0] for p in self._pairs))

        correct_count = sum(
            1 for k, v in answer_pairs.items() if expected_map.get(k) == v
        )
        total = len(self._pairs)
        all_correct = correct_count == total

        expected_str = ",".join(f"{p[0]}:{p[1]}" for p in self._pairs)

        self._result = ExerciseResult(
            correct=all_correct,
            expected=expected_str,
            received=answer,
            error_type=ErrorType.CORRECT if all_correct else ErrorType.UNKNOWN,
            detail={
                "correct_count": correct_count,
                "total": total,
                "accuracy": correct_count / total if total > 0 else 0.0,
            },
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "All matched correctly!", "correct": True}
        detail = self._result.detail
        return {
            "message": f"You got {detail['correct_count']}/{detail['total']} correct.",
            "correct": False,
            "correct_pairs": {p[0]: p[1] for p in self._pairs},
        }
