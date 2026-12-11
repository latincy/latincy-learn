"""Relative rewrite: turn "… et eum …" into a relative clause.

Initium §III "Verte 'et eum' … in relativa" in full: the learner sees two
coordinated clauses, the second resuming a noun of the first with a form of
*is, ea, id*, and writes the sentence with a relative clause instead. The
item is made backwards from a real relative clause in the passage — the
clause is lifted out, its relative pronoun replaced by the matching form of
*is* and joined with *et* — so the passage's own sentence is the answer.

``relative_pronoun`` drills the agreement rule on a fixed sentence; here the
learner also has to put the clause back next to its antecedent. Graded on
the words (punctuation ignored); a wrong relative pronoun is diagnosed
feature by feature, as in ``relative_pronoun``.

A projection of syntax (``acl:relcl``) + morph; *is* and *qui* are closed
tables, so no lexicon is needed.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.exercises.recall import words_of
from latincy_learn.exercises.relative_pronoun import QUI, readings
from latincy_learn.display import join_tokens
from latincy_learn.text import fold

_GENDERS = ("Masc", "Fem", "Neut")

#: (Case, Number) -> forms of *is, ea, id* in Masc / Fem / Neut order.
IS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("Nom", "Sing"): ("is", "ea", "id"),
    ("Gen", "Sing"): ("eius", "eius", "eius"),
    ("Dat", "Sing"): ("ei", "ei", "ei"),
    ("Acc", "Sing"): ("eum", "eam", "id"),
    ("Abl", "Sing"): ("eo", "ea", "eo"),
    ("Nom", "Plur"): ("ei", "eae", "ea"),
    ("Gen", "Plur"): ("eorum", "earum", "eorum"),
    ("Dat", "Plur"): ("eis", "eis", "eis"),
    ("Acc", "Plur"): ("eos", "eas", "ea"),
    ("Abl", "Plur"): ("eis", "eis", "eis"),
}


def is_form(case: str, number: str, gender: str) -> str | None:
    forms = IS.get((case, number))
    if not forms or gender not in _GENDERS:
        return None
    return forms[_GENDERS.index(gender)]


class RelativeRewriteExercise(Exercise):
    """Rewrite "… et is …" as one sentence with a relative clause."""

    TYPE_NAME = "relative_rewrite"
    REQUIRED_LAYERS = frozenset({"syntax", "morph"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._target: int = 0
        self._antecedent: int = 0
        self._answer: list[str] = []
        self._answer_glue: tuple[int, ...] = ()
        self._pronoun: str = ""
        self._want: dict[str, str] = {}

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        target_idx: int,
        antecedent_idx: int,
        answer_tokens: list[str],
        pronoun: str,
        want: dict[str, str],
        answer_glue: list[int] | tuple[int, ...] = (),
    ) -> None:
        """``tokens``: the two-clause version; ``target_idx``: its *is* form;
        ``answer_tokens``: the passage's sentence; ``pronoun``: the relative
        it uses; ``want``: that pronoun's Case / Number / Gender;
        ``answer_glue``: indices of ``answer_tokens`` written onto the token
        before them (split enclitics)."""
        if fold(pronoun) not in {fold(w) for w in answer_tokens}:
            raise ValueError("the answer must contain the relative pronoun")
        self._tokens = list(tokens)
        self._target, self._antecedent = target_idx, antecedent_idx
        self._answer = list(answer_tokens)
        self._answer_glue = tuple(answer_glue)
        self._pronoun = pronoun
        self._want = dict(want)
        self._prepared = True

    @property
    def answer(self) -> str:
        return join_tokens(self._answer, self._answer_glue)

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "relative_rewrite",
            "tokens": list(self._tokens),
            "target_index": self._target,
            "head_index": self._antecedent,
            "instruction": instruction("relative_rewrite"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        given = [fold(w) for w in words_of(str(answer))]
        expected = [fold(w) for w in words_of(self._answer)]
        correct = _attach_enclitics(given) == _attach_enclitics(expected)
        error = ErrorType.CORRECT if correct else ErrorType.UNKNOWN
        diff: dict[str, list[str]] = {}
        if not correct:
            # The first form of qui the learner wrote, read against the target.
            used = next((w for w in given if readings(w)), None)
            if used and used != fold(self._pronoun):
                best = min(readings(used), key=lambda r: sum(r[k] != self._want.get(k) for k in r))
                diff = {k: [self._want[k], best[k]] for k in ("Gender", "Number", "Case")
                        if best[k] != self._want.get(k)}
                error = {"Gender": ErrorType.WRONG_GENDER, "Number": ErrorType.WRONG_NUMBER,
                         "Case": ErrorType.WRONG_CASE}.get(next(iter(diff), ""), ErrorType.UNKNOWN)
        self._result = ExerciseResult(
            correct=correct, expected=self.answer, received=str(answer), error_type=error,
            detail={"want": dict(self._want), "diff": diff, "pronoun": self._pronoun},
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
                           ("tokens", "target_index", "head_index", "instruction")}
        base["correct_answer"] = self.answer
        # The passage's tokens split an enclitic from its word; the learner
        # writes "minimeque".
        base["accepted"] = list(dict.fromkeys([self.answer, _join(_attach_enclitics(self._answer))]))
        base["loose"] = True                       # graded on the words, punctuation ignored
        base["target_features"] = {k: self._want[k] for k in ("Case", "Number", "Gender")}
        # Every reading of every qui form, so the engine can name a wrong pick.
        base["analyses"] = {
            fold(form): ["|".join(f"{k}={r[k]}" for k in ("Case", "Number", "Gender")) for r in readings(form)]
            for form in {f for forms in QUI.values() for f in forms}
        }
        base["metadata"] = {"want": dict(self._want), "pronoun": self._pronoun,
                            "antecedent": self._tokens[self._antecedent]}
        return base


#: Enclitics a tokenizer splits off as words of their own (never *ne*,
#: which is also a word).
_ENCLITICS = frozenset({"que", "ue"})


def _attach_enclitics(words: list[str]) -> list[str]:
    """``["minime", "que"]`` -> ``["minimeque"]``."""
    out: list[str] = []
    for w in words:
        if out and fold(w) in _ENCLITICS and any(c.isalnum() for c in out[-1]):
            out[-1] += w
        else:
            out.append(w)
    return out


def _join(tokens: list[str]) -> str:
    """Tokens as running text: punctuation attached to the word before it."""
    return join_tokens(tokens)

