"""Relative pronoun: choose the form of qui, quae, quod the clause needs.

Initium §III ("Verte 'et eum' … in relativa": turn the second clause into a
relative clause) drills the rule textbooks state as: the relative takes its
gender and number from the antecedent, its case from its job in its own
clause. Here a real relative clause from the passage is the item: the
pronoun is blanked, the antecedent marked, and every distractor gets exactly
one of the three features wrong — so a wrong pick names the misapplied rule
(WRONG_GENDER / WRONG_NUMBER / WRONG_CASE).

A projection of syntax (``acl:relcl``, the pronoun's role) + morph; the
forms are a closed table, so no lexicon is needed.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold

_GENDERS = ("Masc", "Fem", "Neut")

#: (Case, Number) -> forms in Masc / Fem / Neut order.
QUI: dict[tuple[str, str], tuple[str, str, str]] = {
    ("Nom", "Sing"): ("qui", "quae", "quod"),
    ("Gen", "Sing"): ("cuius", "cuius", "cuius"),
    ("Dat", "Sing"): ("cui", "cui", "cui"),
    ("Acc", "Sing"): ("quem", "quam", "quod"),
    ("Abl", "Sing"): ("quo", "qua", "quo"),
    ("Nom", "Plur"): ("qui", "quae", "quae"),
    ("Gen", "Plur"): ("quorum", "quarum", "quorum"),
    ("Dat", "Plur"): ("quibus", "quibus", "quibus"),
    ("Acc", "Plur"): ("quos", "quas", "quae"),
    ("Abl", "Plur"): ("quibus", "quibus", "quibus"),
}


def qui_form(case: str, number: str, gender: str) -> str | None:
    forms = QUI.get((case, number))
    if not forms or gender not in _GENDERS:
        return None
    return forms[_GENDERS.index(gender)]


def readings(form: str) -> list[dict[str, str]]:
    """Every (Case, Number, Gender) a form of qui can be (``quae``: four)."""
    key = fold(form)
    return [
        {"Case": c, "Number": n, "Gender": g}
        for (c, n), forms in QUI.items()
        for g, f in zip(_GENDERS, forms)
        if f == key
    ]


class RelativePronounExercise(Exercise):
    """Pick the relative pronoun that agrees with its antecedent and role."""

    TYPE_NAME = "relative_pronoun"
    REQUIRED_LAYERS = frozenset({"syntax", "morph"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._target: int = 0
        self._antecedent: int = 0
        self._want: dict[str, str] = {}
        self._options: list[str] = []

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        target_idx: int,
        antecedent_idx: int,
        want: dict[str, str],
        options: list[str],
    ) -> None:
        """``want`` = the pronoun's Case / Number / Gender."""
        answer = qui_form(want.get("Case", ""), want.get("Number", ""), want.get("Gender", ""))
        if answer is None or fold(answer) != fold(tokens[target_idx]):
            raise ValueError("target must be the qui form its features call for")
        if answer not in options:
            raise ValueError("answer must be among the options")
        self._tokens = list(tokens)
        self._target, self._antecedent = target_idx, antecedent_idx
        self._want = dict(want)
        self._options = list(options)
        self._prepared = True

    @property
    def answer(self) -> str:
        return self._tokens[self._target]

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        shown = list(self._tokens)
        shown[self._target] = "_____"
        return {
            "type": "relative_pronoun",
            "tokens": shown,
            "target_index": self._target,
            "head_index": self._antecedent,
            "options": list(self._options),
            "instruction": instruction("relative_pronoun"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        correct = fold(received) == fold(self.answer)
        error = ErrorType.CORRECT if correct else ErrorType.UNKNOWN
        diff: dict[str, list[str]] = {}
        if not correct and readings(received):
            # The reading of the learner's form nearest the target names the slip.
            best = min(readings(received), key=lambda r: sum(r[k] != self._want[k] for k in r))
            diff = {k: [self._want[k], best[k]] for k in ("Gender", "Number", "Case") if best[k] != self._want[k]}
            error = {"Gender": ErrorType.WRONG_GENDER, "Number": ErrorType.WRONG_NUMBER,
                     "Case": ErrorType.WRONG_CASE}.get(next(iter(diff), ""), ErrorType.UNKNOWN)
        self._result = ExerciseResult(
            correct=correct, expected=self.answer, received=received, error_type=error,
            detail={"want": dict(self._want), "diff": diff,
                    "antecedent": self._tokens[self._antecedent]},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self.answer}", "correct": False,
                "diff": self._result.detail["diff"]}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in
                           ("tokens", "target_index", "head_index", "options", "instruction")}
        base["correct_answer"] = self.answer
        base["metadata"] = {"want": dict(self._want), "antecedent": self._tokens[self._antecedent]}
        return base
