"""Principal parts: one part of the dictionary entry is missing — supply it.

D'Ooge §367 / §515 ("Give the principal parts and meaning of the following
verbs"). The entry comes from latincy-lexicon (Whitaker's), formatted as a
textbook gives it (``ambulo, ambulare, ambulavi, ambulatum``; ``rex,
regis, m.``).

``principal_parts`` is verbs only, as the term is used in teaching;
``principal_parts_extended`` adds nouns (the genitive and gender slots).
The answer is typed. Options are still made and kept in the item's metadata:
verb distractors are *plausible wrong formations* — the perfect built by
another conjugation's pattern (``timavi`` for ``timui``) — which is the error
learners actually make; noun distractors for the genitive slot are other real
forms of the same noun. With ``choices=True`` (``latincy-learn generate
--choices``) they are shown and the card is multiple choice.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold


class PrincipalPartsExercise(Exercise):
    """Fill the blanked slot of a dictionary entry."""

    TYPE_NAME = "principal_parts"
    REQUIRED_LAYERS = frozenset({"lemma", "lexicon"})

    def __init__(self, nlp: Any = None, *, choices: bool = False, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self.choices = choices
        self._parts: list[str] = []
        self._slot: int = 1
        self._options: list[str] = []
        self._tokens: list[str] = []
        self._target: int | None = None
        self._lemma: str = ""

    def prepare(  # type: ignore[override]
        self,
        parts: list[str],
        slot: int,
        options: list[str],
        tokens: list[str] | None = None,
        target_idx: int | None = None,
        lemma: str = "",
    ) -> None:
        if not 0 < slot < len(parts):
            raise ValueError("slot must name a part after the headword")
        if fold(parts[slot]) not in {fold(o) for o in options}:
            raise ValueError("the missing part must be among the options")
        self._parts = list(parts)
        self._slot = slot
        self._options = list(options)
        self._tokens = list(tokens or [])
        self._target = target_idx
        self._lemma = lemma or parts[0]
        self._prepared = True

    @property
    def answer(self) -> str:
        return self._parts[self._slot]

    @property
    def accepted(self) -> list[str]:
        """Typed answers that count: the entry's own form, and the variants a textbook accepts.

        A gender without its period (``m``); a deponent's participle without
        ``sum`` (``furatus``); a perfect in -ii beside -ivi (``audii``, A&G §181);
        a genitive in -i beside -ii from a noun in -ius / -ium (``consili``,
        A&G §49b). Matching is by :func:`fold`, so u/v and macrons don't count.
        """
        answer = self.answer
        out = [answer, answer.rstrip(".")]
        if answer.endswith(" sum"):
            out.append(answer[: -len(" sum")])
        if self._slot == 2 and fold(answer).endswith("iui"):       # a verb's perfect (a noun's slot 2 is its gender)
            out.append(answer[:-3] + "ii")
        if self._slot == 1 and fold(answer).endswith("ii") and fold(self._parts[0]).endswith(("ius", "ium")):
            out.append(answer[:-1])                                 # the genitive of filius, consilium
        return list(dict.fromkeys(out))

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        shown = list(self._parts)
        shown[self._slot] = "_____"
        shown_card = {
            "type": self.TYPE_NAME,
            "entry": ", ".join(shown),
            "tokens": list(self._tokens),
            "target_index": self._target,
            "instruction": instruction(self.TYPE_NAME),
        }
        if self.choices:
            shown_card["options"] = list(self._options)
        return shown_card

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        correct = fold(received) in {fold(a) for a in self.accepted}
        self._result = ExerciseResult(
            correct=correct, expected=self.answer, received=received,
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"lemma": self._lemma, "slot": self._slot},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self.answer}", "correct": False, "entry": ", ".join(self._parts)}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in
                           ("entry", "tokens", "target_index", "options", "instruction") if k in presentation}
        base["correct_answer"] = self.answer
        if len(self.accepted) > 1:        # a gender without its period, a variant form
            base["accepted"] = self.accepted
        base["metadata"] = {"lemma": self._lemma, "parts": list(self._parts), "slot": self._slot,
                            "options": list(self._options)}
        return base


class PrincipalPartsExtendedExercise(PrincipalPartsExercise):
    """Fill the blanked slot of a dictionary entry: verbs and nouns."""

    TYPE_NAME = "principal_parts_extended"
