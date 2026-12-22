"""Who is who: the name is gapped; pick it from the passage's other names.

Entities are the referential anchors a reader tracks ("super-content words"),
so gapping a name and offering the passage's other names of the same kind
(person vs person, people vs people) drills exactly the who-did-what-to-whom
reading that comprehension questions are about. A projection of the
``entity`` layer; an optional knowledge base adds a one-line description of
the answer as a hint.
"""
from __future__ import annotations

from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold

_GAP = "_____"


class WhoIsWhoExercise(Exercise):
    """Multiple choice over entity names; the target span is gapped."""

    REQUIRED_LAYERS = frozenset({"entity"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._doc: Any = None
        self._sentence_text: str = ""
        self._span: tuple[int, int] = (0, 0)
        self._options: list[str] = []
        self._ent_type: str = ""
        self._description: str = ""
        self._lemmas: dict[str, str] = {}

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        span: tuple[int, int],
        options: list[str],
        ent_type: str = "",
        description: str = "",
        lemmas: dict[str, str] | None = None,
    ) -> None:
        """``span`` is ``(start, end)`` token indices (end exclusive); ``lemmas``
        maps each option to its lemma so a wrong *form* of the right name can
        be told apart from a wrong name."""
        self._sentence_text = sentence
        self._span = span
        self._options = list(options)
        self._ent_type = ent_type
        self._description = description
        self._lemmas = {k.lower(): v.lower() for k, v in (lemmas or {}).items()}
        if self.nlp:
            self._doc = self.nlp(sentence)
        self._prepared = True

    def _tokens(self) -> list[str]:
        if self._doc is not None:
            return dsp.words(self._doc)
        return self._sentence_text.split()

    @property
    def target(self) -> str:
        start, end = self._span
        return " ".join(self._tokens()[start:end])

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        start, end = self._span
        if self._doc is not None:
            kept = [t for t in self._doc if not start < t.i < end]
            sentence = dsp.sentence_text(kept, {start: _GAP})
        else:
            words = self._tokens()
            sentence = " ".join(words[:start] + [_GAP] + words[end:])
        return {
            "type": "who_is_who",
            "sentence": sentence,
            "options": list(self._options),
            "ent_type": self._ent_type,
            "instruction": instruction("who_is_who"),
            "hint": self._description,
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        target = self.target
        correct = fold(received) == fold(target)
        if correct:
            error_type = ErrorType.CORRECT
        else:
            got, want = self._lemmas.get(received.lower()), self._lemmas.get(target.lower())
            if got and want and got == want:
                error_type = ErrorType.WRONG_CASE          # right name, wrong form
            elif received.lower() in {o.lower() for o in self._options}:
                error_type = ErrorType.WRONG_LEMMA_SAME_POS  # a different name
            else:
                error_type = ErrorType.UNKNOWN
        self._result = ExerciseResult(
            correct=correct,
            expected=target,
            received=received,
            error_type=error_type,
            detail={"ent_type": self._ent_type, "span": list(self._span)},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {
            "message": f"Expected: {self.target}",
            "correct": False,
            "error_type": self._result.error_type.value,
            "expected": self.target,
            "hint": self._description,
        }
