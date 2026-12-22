"""Free-response cloze exercise with morph-aware fuzzy validation."""
from __future__ import annotations

from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.exercises.cloze import _classify_morph_error
from latincy_learn.text import fold


class FreeResponseClozeExercise(Exercise):
    """Type the missing word — full pipeline error classification."""

    REQUIRED_LAYERS = frozenset({"morph", "lemma"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._doc: Any = None
        self._target_idx: int = 0
        self._target_token: Any = None
        self._sentence_text: str = ""
        self._similarity_threshold: float = 0.6
        self._cue: dict[str, str] | None = None
        self._accepted: list[str] = []

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_idx: int = 0,
        similarity_threshold: float = 0.6,
        cue: dict[str, str] | None = None,
        accepted: list[str] | None = None,
    ) -> None:
        """``cue``: ``{"kind": "lemma" | "gloss", "text": ...}`` shown with
        the blank (the dictionary form, or an English meaning). ``accepted``:
        other spellings of the same form that count as right (``consilii``
        for the passage's ``consili``)."""
        self._sentence_text = sentence
        self._cue = dict(cue) if cue and cue.get("text") else None
        self._accepted = [a for a in (accepted or []) if a]
        self._target_idx = target_idx
        self._similarity_threshold = similarity_threshold

        if self.nlp:
            self._doc = self.nlp(sentence)
            self._target_token = self._doc[target_idx]

        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        if self._doc:
            display = dsp.sentence_text(self._doc, {self._target_idx: "______"})
        else:
            display = self._sentence_text
        out = {
            "type": "free_response_cloze",
            "sentence": display,
            "instruction": "Type the missing word.",
        }
        if self._cue:
            out["cue"] = dict(self._cue)
        return out

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        expected = dsp.surface(self._target_token) if self._target_token else ""
        answer_clean = answer.strip()
        correct = bool(answer_clean) and fold(answer_clean) in {fold(a) for a in [expected, *self._accepted] if a}
        error_type = ErrorType.CORRECT if correct else self._classify_error(answer_clean)

        self._result = ExerciseResult(
            correct=correct,
            expected=expected,
            received=answer_clean,
            error_type=error_type,
            detail=self._build_detail(answer_clean),
        )
        return self._result

    @property
    def accepted(self) -> list[str]:
        """The passage's form, then the other spellings that count as right."""
        expected = dsp.surface(self._target_token) if self._target_token else ""
        out: list[str] = []
        for a in [expected, *self._accepted]:
            if a and fold(a) not in {fold(x) for x in out}:
                out.append(a)
        return out

    def _classify_error(self, answer: str) -> ErrorType:
        if not self.nlp or not self._target_token:
            return ErrorType.UNKNOWN

        target = self._target_token
        answer_doc = self.nlp(answer)
        if not answer_doc:
            return ErrorType.UNKNOWN

        answer_token = answer_doc[0]

        # Same lemma -> morphological error
        if answer_token.lemma_.lower() == target.lemma_.lower():
            return _classify_morph_error(target, answer_token)

        # Semantic similarity check
        if target.has_vector and answer_token.has_vector:
            similarity = target.similarity(answer_token)
            if similarity >= self._similarity_threshold:
                return ErrorType.SEMANTICALLY_CLOSE

        # Different lemma, same POS
        if answer_token.pos_ == target.pos_:
            return ErrorType.WRONG_LEMMA_SAME_POS

        return ErrorType.WRONG_LEMMA_DIFF_POS

    def _build_detail(self, answer: str) -> dict[str, Any]:
        detail: dict[str, Any] = {}
        if self._target_token:
            detail["target_morph"] = self._target_token.morph.to_dict()
            detail["target_lemma"] = self._target_token.lemma_
            detail["target_pos"] = self._target_token.pos_
        if self.nlp and answer:
            answer_doc = self.nlp(answer)
            if answer_doc:
                tok = answer_doc[0]
                detail["answer_morph"] = tok.morph.to_dict()
                detail["answer_lemma"] = tok.lemma_
                detail["answer_pos"] = tok.pos_
        return detail

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}

        _ERROR_HINTS = {
            ErrorType.WRONG_CASE: "Right word, wrong case.",
            ErrorType.WRONG_NUMBER: "Right word, wrong number.",
            ErrorType.WRONG_TENSE: "Right word, wrong tense.",
            ErrorType.WRONG_MOOD: "Right word, wrong mood.",
            ErrorType.WRONG_VOICE: "Right word, wrong voice.",
            ErrorType.WRONG_PERSON: "Right word, wrong person.",
            ErrorType.WRONG_GENDER: "Right word, wrong gender.",
            ErrorType.WRONG_DEGREE: "Right word, wrong degree.",
            ErrorType.SEMANTICALLY_CLOSE: "Close meaning, but not the right word.",
            ErrorType.WRONG_LEMMA_SAME_POS: "Different word entirely.",
            ErrorType.WRONG_LEMMA_DIFF_POS: "Different word and different part of speech.",
        }
        hint = _ERROR_HINTS.get(self._result.error_type, "")

        return {
            "message": f"The correct answer is: {self._result.expected}",
            "correct": False,
            "error_type": self._result.error_type.value,
            "hint": hint,
        }
