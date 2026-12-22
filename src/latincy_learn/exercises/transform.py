"""Transform: change one feature — the "Verte …" drills.

Initium §§VIII–XIII "Verte in tempus perfectum / futurum / …", §XVII "Verte
passive"; Ora Maritima p. 124 "Practice in all persons of the Singular and
Plural"; D'Ooge §§26, 30 "Write the plural". Needs latincy-lexicon's
generator to produce the target forms (``lexicon`` pseudo-layer).

Two scopes:
- **word** — one form changes (a verb's tense, a noun's number when nothing
  agrees with it); options are other forms of the same lemma.
- **sentence** — active -> passive: the object becomes the subject, the
  subject becomes the agent (a/ab + ablative for a person, bare ablative for
  a thing), the verb turns passive and agrees with its new subject. Options
  are whole sentences, the distractors each getting one step wrong.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold

SCOPES = ("word", "sentence")


class TransformExercise(Exercise):
    """Choose the form (or sentence) after changing one feature."""

    TYPE_NAME = "transform"
    REQUIRED_LAYERS = frozenset({"morph", "lemma", "lexicon"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._target: int | None = None
        self._feature: str = ""
        self._from: str = ""
        self._to: str = ""
        self._answer: str = ""
        self._options: list[str] = []
        self._scope: str = "word"
        self._lemma: str = ""

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        target_idx: int | None,
        feature: str,
        from_value: str,
        to_value: str,
        answer: str,
        options: list[str],
        scope: str = "word",
        lemma: str = "",
    ) -> None:
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}")
        if fold(answer) not in {fold(o) for o in options}:
            raise ValueError("answer must be among the options")
        self._tokens = list(tokens)
        self._target = target_idx
        self._feature, self._from, self._to = feature, from_value, to_value
        self._answer = answer
        self._options = list(options)
        self._scope = scope
        self._lemma = lemma
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "transform",
            "tokens": list(self._tokens),
            "target_index": self._target,
            "scope": self._scope,
            "features": {self._feature: f"{self._from} → {self._to}"},
            "options": list(self._options),
            "instruction": instruction("transform"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = " ".join(str(answer).split())
        correct = fold(received) == fold(self._answer)
        if correct:
            error = ErrorType.CORRECT
        elif self._scope == "word" and self._target is not None and fold(received) == fold(self._tokens[self._target]):
            error = {"Tense": ErrorType.WRONG_TENSE, "Number": ErrorType.WRONG_NUMBER,
                     "Voice": ErrorType.WRONG_VOICE, "Person": ErrorType.WRONG_PERSON}.get(self._feature, ErrorType.UNKNOWN)
        else:
            error = ErrorType.UNKNOWN
        self._result = ExerciseResult(
            correct=correct, expected=self._answer, received=received, error_type=error,
            detail={"feature": self._feature, "from": self._from, "to": self._to, "scope": self._scope},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self._answer}", "correct": False, "expected": self._answer}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in
                           ("tokens", "target_index", "scope", "features", "options", "instruction")}
        base["correct_answer"] = self._answer
        base["metadata"] = {"feature": self._feature, "from": self._from, "to": self._to,
                            "scope": self._scope, "lemma": self._lemma}
        return base
