"""Collocation-based paired cloze exercise."""
from __future__ import annotations

import random
from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult


class SemanticPairClozeExercise(Exercise):
    """Double-blank cloze where both targets are collocates.

    Given a sentence containing two words that frequently co-occur (high PPMI),
    blanks both and asks the learner to fill them. The factory
    (``generation.make_semantic_pair_exercise``) gives each blank wrong
    options in the answer's own paradigm cell, so only the pairing decides.
    """

    REQUIRED_LAYERS = frozenset({"ppmi"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._sentence: str = ""
        self._target_a_idx: int = 0
        self._target_b_idx: int = 0
        self._target_a: str = ""
        self._target_b: str = ""
        self._options_a: list[str] = []
        self._options_b: list[str] = []
        self._ppmi_score: float = 0.0

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_a_idx: int,
        target_b_idx: int,
        options_a: list[str] | None = None,
        options_b: list[str] | None = None,
        ppmi_score: float = 0.0,
    ) -> None:
        """Set up paired cloze from NLP-analyzed sentence.

        Args:
            sentence: The full sentence text.
            target_a_idx: Token index of first blank.
            target_b_idx: Token index of second blank.
            options_a: MC options for first blank (including correct answer).
            options_b: MC options for second blank (including correct answer).
            ppmi_score: PPMI co-occurrence score between the two targets.
        """
        self._sentence = sentence
        self._target_a_idx = target_a_idx
        self._target_b_idx = target_b_idx
        self._ppmi_score = ppmi_score

        if self.nlp:
            doc = self.nlp(sentence)
            self._target_a = dsp.surface(doc[target_a_idx])
            self._target_b = dsp.surface(doc[target_b_idx])
        else:
            # Fallback for testing without NLP
            tokens = sentence.split()
            self._target_a = tokens[target_a_idx] if target_a_idx < len(tokens) else ""
            self._target_b = tokens[target_b_idx] if target_b_idx < len(tokens) else ""

        self._options_a = options_a if options_a else [self._target_a]
        self._options_b = options_b if options_b else [self._target_b]

        # Ensure correct answers are in options
        if self._target_a not in self._options_a:
            self._options_a.append(self._target_a)
        if self._target_b not in self._options_b:
            self._options_b.append(self._target_b)

        random.shuffle(self._options_a)
        random.shuffle(self._options_b)
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        if self.nlp:
            display = dsp.sentence_text(
                self.nlp(self._sentence), {self._target_a_idx: "___A___", self._target_b_idx: "___B___"})
        else:
            words = self._sentence.split()
            words[self._target_a_idx] = "___A___"
            words[self._target_b_idx] = "___B___"
            display = " ".join(words)

        return {
            "type": "semantic_pair_cloze",
            "sentence": display,
            "options_a": self._options_a,
            "options_b": self._options_b,
            "instruction": "Fill both blanks. These words frequently appear together.",
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        """Evaluate answer as 'word_a|word_b'."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        parts = answer.split("|")
        answer_a = parts[0].strip() if len(parts) > 0 else ""
        answer_b = parts[1].strip() if len(parts) > 1 else ""

        correct_a = answer_a.lower() == self._target_a.lower()
        correct_b = answer_b.lower() == self._target_b.lower()
        correct = correct_a and correct_b

        error_type = ErrorType.CORRECT if correct else ErrorType.UNKNOWN
        if not correct and (correct_a or correct_b):
            error_type = ErrorType.SEMANTICALLY_CLOSE

        self._result = ExerciseResult(
            correct=correct,
            expected=f"{self._target_a}|{self._target_b}",
            received=answer,
            error_type=error_type,
            detail={
                "correct_a": correct_a,
                "correct_b": correct_b,
                "ppmi_score": self._ppmi_score,
            },
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {
                "message": "Correct! These words are strong collocates.",
                "correct": True,
                "ppmi": self._ppmi_score,
            }
        return {
            "message": f"Expected: {self._target_a} and {self._target_b}",
            "correct": False,
            "correct_a": self._target_a,
            "correct_b": self._target_b,
            "ppmi": self._ppmi_score,
        }
