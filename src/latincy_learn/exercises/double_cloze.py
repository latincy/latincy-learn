"""Double cloze exercise testing grammatical contrast."""
from __future__ import annotations

import random
from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.text import fold


class DoubleClozeExercise(Exercise):
    """Two blanks testing grammatical contrast (case, tense, etc.)."""

    REQUIRED_LAYERS = frozenset({"morph", "lemma"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._doc: Any = None
        self._target_indices: tuple[int, int] = (0, 0)
        self._target_tokens: tuple[Any, Any] = (None, None)
        self._options_a: list[str] = []
        self._options_b: list[str] = []
        self._sentence_text: str = ""
        self._contrast_feature: str = ""

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_indices: tuple[int, int],
        options_a: list[str] | None = None,
        options_b: list[str] | None = None,
        contrast_feature: str = "",
    ) -> None:
        self._sentence_text = sentence
        self._target_indices = target_indices
        self._contrast_feature = contrast_feature

        if self.nlp:
            self._doc = self.nlp(sentence)
            self._target_tokens = (
                self._doc[target_indices[0]],
                self._doc[target_indices[1]],
            )

        tok_a, tok_b = self._target_tokens

        if options_a is not None:
            self._options_a = options_a
        elif tok_a:
            self._options_a = self._morph_variants(tok_a)

        if options_b is not None:
            self._options_b = options_b
        elif tok_b:
            self._options_b = self._morph_variants(tok_b)

        self._prepared = True

    def _morph_variants(self, token: Any) -> list[str]:
        variants = [dsp.surface(token)]
        if self._doc:
            for t in self._doc:
                if (
                    t.lemma_.lower() == token.lemma_.lower()
                    and t.text.lower() != token.text.lower()
                    and dsp.surface(t) not in variants
                ):
                    variants.append(dsp.surface(t))
        random.shuffle(variants)
        return variants

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        if self._doc:
            display = dsp.sentence_text(
                self._doc, {self._target_indices[0]: "___A___", self._target_indices[1]: "___B___"})
        else:
            display = self._sentence_text
        return {
            "type": "double_cloze",
            "sentence": display,
            "options_a": self._options_a,
            "options_b": self._options_b,
            "contrast_feature": self._contrast_feature,
            "instruction": "Choose the correct word for each blank.",
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        """Evaluate answer as 'word_a|word_b'."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        parts = answer.split("|")
        answer_a = parts[0].strip() if len(parts) > 0 else ""
        answer_b = parts[1].strip() if len(parts) > 1 else ""

        tok_a, tok_b = self._target_tokens
        expected_a = dsp.surface(tok_a) if tok_a else ""
        expected_b = dsp.surface(tok_b) if tok_b else ""

        correct_a = fold(answer_a) == fold(expected_a)
        correct_b = fold(answer_b) == fold(expected_b)
        correct = correct_a and correct_b

        error_type = ErrorType.CORRECT if correct else ErrorType.UNKNOWN
        if not correct and self._contrast_feature:
            feature_map = {
                "Case": ErrorType.WRONG_CASE,
                "Number": ErrorType.WRONG_NUMBER,
                "Tense": ErrorType.WRONG_TENSE,
                "Mood": ErrorType.WRONG_MOOD,
                "Voice": ErrorType.WRONG_VOICE,
                "Person": ErrorType.WRONG_PERSON,
                "Gender": ErrorType.WRONG_GENDER,
            }
            error_type = feature_map.get(self._contrast_feature, ErrorType.UNKNOWN)

        self._result = ExerciseResult(
            correct=correct,
            expected=f"{expected_a}|{expected_b}",
            received=answer,
            error_type=error_type,
            detail={
                "correct_a": correct_a,
                "correct_b": correct_b,
                "contrast_feature": self._contrast_feature,
            },
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        tok_a, tok_b = self._target_tokens
        expected_a = dsp.surface(tok_a) if tok_a else ""
        expected_b = dsp.surface(tok_b) if tok_b else ""
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {
            "message": f"Expected: {expected_a} and {expected_b}",
            "correct": False,
            "error_type": self._result.error_type.value,
            "contrast": self._contrast_feature,
        }
