"""Multiple-choice cloze exercise (distractors come from the factory,
``generation.make_cloze_exercise``: words in the answer's paradigm cell)."""
from __future__ import annotations

import random
from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.text import fold


class ClozeExercise(Exercise):
    """Fill-in-the-blank with MC options."""

    REQUIRED_LAYERS = frozenset({"morph", "lemma"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._doc: Any = None
        self._target_idx: int = 0
        self._target_token: Any = None
        self._distractors: list[str] = []
        self._options: list[str] = []
        self._sentence_text: str = ""

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_idx: int = 0,
        distractors: list[str] | None = None,
        num_options: int = 4,
    ) -> None:
        self._sentence_text = sentence
        self._target_idx = target_idx

        if self.nlp:
            self._doc = self.nlp(sentence)
            self._target_token = self._doc[target_idx]

        if distractors is not None:
            self._distractors = distractors[: num_options - 1]
        elif self._doc and self._target_token and self._target_token.has_vector:
            self._distractors = self._generate_distractors(num_options - 1)
        else:
            self._distractors = []

        correct_answer = dsp.surface(self._target_token) if self._target_token else ""
        self._options = [correct_answer] + self._distractors
        random.shuffle(self._options)
        self._prepared = True

    def _generate_distractors(self, n: int) -> list[str]:
        """Generate distractors from doc tokens sharing POS with target."""
        if not self._doc or not self._target_token:
            return []
        target = self._target_token
        candidates = []
        for token in self._doc:
            if (
                token.i != target.i
                and token.pos_ == target.pos_
                and token.text.lower() != target.text.lower()
                and token.has_vector
            ):
                candidates.append(token.text)
        return candidates[:n]

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        if self._doc:
            display = dsp.sentence_text(self._doc, {self._target_idx: "______"})
        else:
            display = self._sentence_text
        return {
            "type": "cloze_mc",
            "sentence": display,
            "options": self._options,
            "instruction": "Choose the word that best completes the sentence.",
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        expected = dsp.surface(self._target_token) if self._target_token else ""
        correct = fold(answer) == fold(expected)
        error_type = ErrorType.CORRECT if correct else self._classify_error(answer)
        self._result = ExerciseResult(
            correct=correct,
            expected=expected,
            received=answer,
            error_type=error_type,
            detail=self._build_detail(answer),
        )
        return self._result

    def _classify_error(self, answer: str) -> ErrorType:
        if not self._doc or not self._target_token or not self.nlp:
            return ErrorType.UNKNOWN
        target = self._target_token
        answer_doc = self.nlp(answer.strip())
        if not answer_doc:
            return ErrorType.UNKNOWN
        answer_token = answer_doc[0]
        if answer_token.lemma_.lower() == target.lemma_.lower():
            return _classify_morph_error(target, answer_token)
        if answer_token.pos_ == target.pos_:
            return ErrorType.WRONG_LEMMA_SAME_POS
        return ErrorType.WRONG_LEMMA_DIFF_POS

    def _build_detail(self, answer: str) -> dict[str, Any]:
        detail: dict[str, Any] = {}
        if self._target_token:
            detail["target_morph"] = self._target_token.morph.to_dict()
            detail["target_lemma"] = self._target_token.lemma_
            detail["target_pos"] = self._target_token.pos_
        return detail

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {
            "message": f"The correct answer is: {self._result.expected}",
            "correct": False,
            "error_type": self._result.error_type.value,
        }


def _classify_morph_error(target: Any, answer_token: Any) -> ErrorType:
    """Classify morphological error between same-lemma tokens.

    Shared by ClozeExercise and FreeResponseClozeExercise.
    """
    target_morph = target.morph.to_dict()
    answer_morph = answer_token.morph.to_dict()
    morph_map = {
        "Case": ErrorType.WRONG_CASE,
        "Number": ErrorType.WRONG_NUMBER,
        "Tense": ErrorType.WRONG_TENSE,
        "Mood": ErrorType.WRONG_MOOD,
        "Voice": ErrorType.WRONG_VOICE,
        "Person": ErrorType.WRONG_PERSON,
        "Gender": ErrorType.WRONG_GENDER,
        "Degree": ErrorType.WRONG_DEGREE,
    }
    for feature, error in morph_map.items():
        if target_morph.get(feature) != answer_morph.get(feature):
            return error
    return ErrorType.UNKNOWN
