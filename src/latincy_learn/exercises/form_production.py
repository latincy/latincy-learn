"""Form production: the word is replaced by its dictionary form; type the form.

Initium §XIV "Adde verba" — "Cum custodes (excitare) …" — with the target
features shown as chips (Tense / Person / Number …), since a context alone
rarely fixes a tense. Graded on folded spelling (macrons, i/j, u/v
ignored). When latincy-lexicon is present the lemma's paradigm rides along
as ``analyses``, so a wrong answer that is a *real* form is diagnosed by
the feature that differs — the morphological error taxonomy in ``ErrorType``
("you gave the accusative; the sentence needs the nominative").
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold

#: Features shown as the production target, per part of speech.
TARGET_FEATURES: dict[str, tuple[str, ...]] = {
    "VERB": ("Person", "Number", "Tense", "Mood", "Voice"),
    "AUX": ("Person", "Number", "Tense", "Mood"),
    "NOUN": ("Case", "Number"),
    "PROPN": ("Case", "Number"),
    "ADJ": ("Case", "Number", "Gender", "Degree"),
}

#: Which feature mismatch names which error, most diagnostic first.
_FEATURE_ERRORS: tuple[tuple[str, ErrorType], ...] = (
    ("Case", ErrorType.WRONG_CASE),
    ("Number", ErrorType.WRONG_NUMBER),
    ("Tense", ErrorType.WRONG_TENSE),
    ("Mood", ErrorType.WRONG_MOOD),
    ("Voice", ErrorType.WRONG_VOICE),
    ("Person", ErrorType.WRONG_PERSON),
    ("Gender", ErrorType.WRONG_GENDER),
    ("Degree", ErrorType.WRONG_DEGREE),
)


def diagnose(target: dict[str, str], got: dict[str, str]) -> tuple[ErrorType, dict[str, tuple[str, str]]]:
    """The ErrorType for answering ``got`` when ``target`` was wanted, and the
    full feature diff ``{feature: (wanted, given)}``."""
    diff = {k: (v, got[k]) for k, v in target.items() if k in got and got[k] != v}
    for feature, error in _FEATURE_ERRORS:
        if feature in diff:
            return error, diff
    return ErrorType.UNKNOWN, diff


class FormProductionExercise(Exercise):
    """Type the inflected form of ``(lemma)`` that the sentence needs."""

    TYPE_NAME = "form_production"
    REQUIRED_LAYERS = frozenset({"morph", "lemma"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._target: int = 0
        self._lemma: str = ""
        self._features: dict[str, str] = {}
        self._accepted: list[str] = []
        self._analyses: dict[str, list[dict[str, str]]] = {}

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        target_idx: int,
        lemma: str,
        features: dict[str, str],
        accepted: list[str] | None = None,
        analyses: dict[str, list[dict[str, str]]] | None = None,
    ) -> None:
        """``accepted`` are spellings graded right (the passage form first);
        ``analyses`` maps folded forms of the lemma to their feature sets."""
        self._tokens = list(tokens)
        self._target = target_idx
        self._lemma = lemma
        self._features = dict(features)
        answer = tokens[target_idx]
        self._accepted = [answer] + [a for a in (accepted or []) if fold(a) != fold(answer)]
        self._analyses = {fold(k): v for k, v in (analyses or {}).items()}
        self._prepared = True

    @property
    def answer(self) -> str:
        return self._tokens[self._target]

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        shown = list(self._tokens)
        shown[self._target] = f"({self._lemma})"
        return {
            "type": "form_production",
            "tokens": shown,
            "target_index": self._target,
            "lemma": self._lemma,
            # The positive is the unmarked degree: part of the target, not a chip.
            "features": {k: v for k, v in self._features.items() if (k, v) != ("Degree", "Pos")},
            "instruction": instruction("form_production"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        key = fold(received)
        correct = key in {fold(a) for a in self._accepted}
        error = ErrorType.CORRECT if correct else ErrorType.UNKNOWN
        detail: dict[str, Any] = {"lemma": self._lemma, "target": dict(self._features)}
        if not correct and key in self._analyses:
            # Pick the reading of the learner's form closest to the target.
            best = min(self._analyses[key], key=lambda f: len(diagnose(self._features, f)[1]))
            error, diff = diagnose(self._features, best)
            detail["diff"] = {k: list(v) for k, v in diff.items()}
        elif not correct:
            error = ErrorType.WRONG_LEMMA_SAME_POS if key and key[:3] != fold(self._lemma)[:3] else ErrorType.UNKNOWN
        self._result = ExerciseResult(
            correct=correct, expected=self.answer, received=received,
            error_type=error, detail=detail,
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {
            "message": f"Expected: {self.answer}",
            "correct": False,
            "error_type": self._result.error_type.value,
            "diff": self._result.detail.get("diff", {}),
        }

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in ("tokens", "target_index", "lemma", "features", "instruction")}
        base["correct_answer"] = self.answer
        base["accepted"] = list(self._accepted)
        # Folded form -> its readings, compact "Case=Acc|Number=Sing" strings,
        # so a static page can diagnose a wrong-but-real form with no model.
        base["analyses"] = {
            k: ["|".join(f"{a}={b}" for a, b in sorted(f.items())) for f in v]
            for k, v in self._analyses.items()
        }
        base["metadata"] = {"lemma": self._lemma, "target": dict(self._features)}
        return base
