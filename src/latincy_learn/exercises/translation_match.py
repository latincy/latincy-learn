"""Translation match exercise — pick the correct English translation."""
from __future__ import annotations

import random
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult


class TranslationMatchExercise(Exercise):
    """Multiple-choice reading comprehension: pick the correct English
    translation for a Latin sentence.

    Example:
        Sentence: "Rex aquam bibit."
        Options: ["The king drinks water.", "The soldier fights.", ...]
        Correct: "The king drinks water."
    """

    REQUIRED_LAYERS = frozenset({"parallel"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._la_sentence: str = ""
        self._en_correct: str = ""
        self._options: list[str] = []

    def prepare(  # type: ignore[override]
        self,
        la_sentence: str,
        en_correct: str,
        en_distractors: list[str],
    ) -> None:
        """Prepare the exercise.

        Args:
            la_sentence: Latin sentence to translate.
            en_correct: Correct English translation.
            en_distractors: Incorrect English translation options.
        """
        self._la_sentence = la_sentence
        self._en_correct = en_correct

        # Shuffle correct answer among distractors
        self._options = [en_correct] + list(en_distractors)
        random.shuffle(self._options)

        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        return {
            "type": "translation_match",
            "sentence": self._la_sentence,
            "options": list(self._options),
            "instruction": "Choose the correct English translation.",
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        answer_clean = answer.strip()
        correct = answer_clean.lower() == self._en_correct.lower()
        error_type = ErrorType.CORRECT if correct else ErrorType.UNKNOWN

        self._result = ExerciseResult(
            correct=correct,
            expected=self._en_correct,
            received=answer_clean,
            error_type=error_type,
            detail={
                "num_options": len(self._options),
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
            "message": f"The correct translation is: {self._en_correct}",
            "correct": False,
        }
