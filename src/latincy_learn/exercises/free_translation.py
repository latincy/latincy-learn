"""Free translation exercise — type the Latin word for an English gloss."""
from __future__ import annotations

from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.text import fold
from latincy_learn.data.lexicon import canonical
from latincy_learn.exercises.cloze import _classify_morph_error

# A gloss names the word, not its form: these features of the target are
# shown with it (the engine's feature chips), so that one form is the answer.
_SHOWN_FEATURES = ("Case", "Number", "Gender", "Degree", "Person", "Tense", "Aspect", "Mood", "Voice")


class FreeTranslationExercise(Exercise):
    """Given a sentence with one word replaced by its English gloss,
    type the correct Latin form.

    Example:
        Sentence: "Rex [water] bibit."
        Expected: "aquam"
    """

    REQUIRED_LAYERS = frozenset({"gloss"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._sentence_text: str = ""
        self._target_idx: int = 0
        self._target_word: str = ""
        self._target_lemma: str = ""
        self._glosses: list[str] = []
        self._doc: Any = None
        self._target_token: Any = None

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_idx: int,
        glosses: list[str],
        target_lemma: str = "",
    ) -> None:
        """Prepare the exercise.

        Args:
            sentence: Original Latin sentence.
            target_idx: Token index of the word to replace with a gloss.
            glosses: English glosses for the target word (e.g. ["water"]).
            target_lemma: Lemma of the target word (for evaluation without NLP).
        """
        self._sentence_text = sentence
        self._target_idx = target_idx
        self._glosses = glosses
        self._target_lemma = target_lemma

        if self.nlp:
            self._doc = self.nlp(sentence)
            self._target_token = self._doc[target_idx]
            self._target_word = dsp.surface(self._target_token)
            if not self._target_lemma:
                self._target_lemma = self._target_token.lemma_
        else:
            # Without NLP, split on whitespace
            words = sentence.split()
            if 0 <= target_idx < len(words):
                self._target_word = words[target_idx]

        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        gloss_display = " / ".join(self._glosses[:3])

        if self._doc:
            display = dsp.sentence_text(self._doc, {self._target_idx: f"[{gloss_display}]"})
        else:
            words = self._sentence_text.split()
            if 0 <= self._target_idx < len(words):
                words[self._target_idx] = f"[{gloss_display}]"
            display = " ".join(words)

        out: dict[str, Any] = {
            "type": "free_translation",
            "sentence": display,
            "glosses": self._glosses,
            "instruction": "Type the Latin word that fits.",
        }
        features = self._features()
        if features:
            out["features"] = features
        return out

    def _features(self) -> dict[str, str]:
        """The target's inflection, in the generator's tense convention (the
        same shape form_production shows)."""
        if self._target_token is None:
            return {}
        try:
            feats = canonical(dict(self._target_token.morph.to_dict()))
        except Exception:
            return {}
        pos = getattr(self._target_token, "pos_", "")
        return {
            k: feats[k] for k in _SHOWN_FEATURES
            if isinstance(feats.get(k), str) and (k, feats[k]) != ("Degree", "Pos")
            and not (k == "Gender" and pos in ("NOUN", "PROPN"))   # a noun's gender is not a choice
        }

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in ("sentence", "glosses", "instruction")}
        if presentation.get("features"):
            base["display"]["features"] = presentation["features"]
        base["correct_answer"] = self._target_word
        base["metadata"] = {"target_lemma": self._target_lemma}
        if self._target_token:
            base["metadata"]["target_pos"] = self._target_token.pos_
            base["metadata"]["target_morph"] = self._target_token.morph.to_dict()
        return base

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        expected = self._target_word
        answer_clean = answer.strip()

        # Exact match (case-insensitive)
        correct = fold(answer_clean) == fold(expected)
        error_type = ErrorType.CORRECT if correct else self._classify_error(answer_clean)

        self._result = ExerciseResult(
            correct=correct,
            expected=expected,
            received=answer_clean,
            error_type=error_type,
            detail=self._build_detail(answer_clean),
        )
        return self._result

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
            if similarity >= 0.6:
                return ErrorType.SEMANTICALLY_CLOSE

        # Different lemma, same POS
        if answer_token.pos_ == target.pos_:
            return ErrorType.WRONG_LEMMA_SAME_POS

        return ErrorType.WRONG_LEMMA_DIFF_POS

    def _build_detail(self, answer: str) -> dict[str, Any]:
        detail: dict[str, Any] = {
            "glosses": self._glosses,
            "target_lemma": self._target_lemma,
        }
        if self._target_token:
            detail["target_morph"] = self._target_token.morph.to_dict()
            detail["target_pos"] = self._target_token.pos_
        if self.nlp and answer:
            answer_doc = self.nlp(answer)
            if answer_doc:
                tok = answer_doc[0]
                detail["answer_lemma"] = tok.lemma_
                detail["answer_pos"] = tok.pos_
                detail["answer_morph"] = tok.morph.to_dict()
        return detail

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")

        if self._result.correct:
            return {
                "message": "Correct!",
                "correct": True,
                "glosses": self._glosses,
            }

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
            "glosses": self._glosses,
        }
