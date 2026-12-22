"""Participle rewrite: replace a relative clause with a participle.

D'Ooge §378 (participles for clauses): *puer qui currit* -> *puer currens*.
The item is a real relative clause from the passage whose relative pronoun
is its subject: the pronoun (and a passive auxiliary) drop out and the verb
becomes a participle agreeing with the antecedent. The learner picks the
participle; each distractor gets one rule wrong — the participle's tense
(present for simultaneous action, perfect passive for completed), its case
(the relative's own case instead of the antecedent's, the classic slip), or
its number.

Needs latincy-lexicon's generator for the participle forms.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold

#: The participle features the options are told apart by.
FEATURES = ("Tense", "Case", "Number")

_ERROR = {"Tense": ErrorType.WRONG_TENSE, "Case": ErrorType.WRONG_CASE, "Number": ErrorType.WRONG_NUMBER}


class ParticipleRewriteExercise(Exercise):
    """Choose the participle that replaces a relative clause."""

    TYPE_NAME = "participle_rewrite"
    REQUIRED_LAYERS = frozenset({"syntax", "morph", "lemma", "lexicon"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._source: list[str] = []
        self._span: tuple[int, int] = (0, 0)
        self._tokens: list[str] = []
        self._target: int = 0
        self._antecedent: int = 0
        self._answer: str = ""
        self._want: dict[str, str] = {}
        self._options: dict[str, dict[str, str]] = {}
        self._lemma: str = ""

    def prepare(  # type: ignore[override]
        self,
        source: list[str],
        span: tuple[int, int],
        tokens: list[str],
        target_idx: int,
        antecedent_idx: int,
        answer: str,
        want: dict[str, str],
        options: dict[str, dict[str, str]],
        lemma: str = "",
    ) -> None:
        """``source``: the passage sentence, ``span`` its relative clause
        (first, last index); ``tokens``: the sentence with the clause
        reduced, ``target_idx`` the blank; ``options``: form -> its
        participle features (the answer included)."""
        if answer not in options:
            raise ValueError("answer must be among the options")
        self._source, self._span = list(source), (int(span[0]), int(span[1]))
        self._tokens = list(tokens)
        self._target, self._antecedent = target_idx, antecedent_idx
        self._answer = answer
        self._want = dict(want)
        self._options = {k: dict(v) for k, v in options.items()}
        self._lemma = lemma
        self._prepared = True

    @property
    def answer(self) -> str:
        return self._answer

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        shown = list(self._tokens)
        shown[self._target] = "_____"
        return {
            "type": "participle_rewrite",
            "source": list(self._source),
            "source_span": list(self._span),
            "tokens": shown,
            "target_index": self._target,
            "head_index": self._antecedent,
            "options": list(self._options),
            "instruction": instruction("participle_rewrite"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        correct = fold(received) == fold(self._answer)
        error = ErrorType.CORRECT if correct else ErrorType.UNKNOWN
        diff: dict[str, list[str]] = {}
        if not correct:
            got = next((f for form, f in self._options.items() if fold(form) == fold(received)), None)
            if got is not None:
                diff = {k: [self._want[k], got[k]] for k in FEATURES if got.get(k) != self._want.get(k)}
                error = _ERROR.get(next(iter(diff), ""), ErrorType.UNKNOWN)
        self._result = ExerciseResult(
            correct=correct, expected=self._answer, received=received, error_type=error,
            detail={"want": dict(self._want), "diff": diff},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self._answer}", "correct": False,
                "diff": self._result.detail["diff"]}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in
                           ("source", "source_span", "tokens", "target_index", "head_index",
                            "options", "instruction")}
        base["correct_answer"] = self._answer
        base["metadata"] = {"want": dict(self._want), "lemma": self._lemma,
                            "options": {k: dict(v) for k, v in self._options.items()}}
        return base
