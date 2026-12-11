"""Dependency click: find the word that stands in relation R to a prompt word.

One exercise shape covers "find the subject of *manet*", "find the object of
*gerebant*" and "which word does *magna* modify?" — the learner clicks a token
in the sentence. A pure projection of the ``syntax`` layer (``dep_`` / ``head``
/ ``children``): no extra NLP, and generatable modelless from a substrate
that was parsed.
"""
from __future__ import annotations

from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.text import fold

#: Relations drilled. ``nsubj`` / ``obj`` / ``iobj`` prompt from the verb to
#: its dependent; ``amod`` from the adjective to its noun; ``nmod`` from a noun
#: to its genitive ("whose?"); ``acl:relcl`` from a relative pronoun to its
#: antecedent (the analysis side of Initium's "Verte 'et eum' … in relativa").
RELATIONS: tuple[str, ...] = ("nsubj", "obj", "iobj", "amod", "nmod", "acl:relcl")

#: Learner-facing prompt per relation; ``{form}`` is the prompt word.
RELATION_PROMPTS: dict[str, str] = {
    "nsubj": "Find the subject of {form}.",
    "obj": "Find the object of {form}.",
    "iobj": "Find the indirect object of {form}.",
    "amod": "Which word does {form} modify?",
    "nmod": "Whose {form}? Find the genitive.",
    "acl:relcl": "Which word does {form} refer to?",
}

#: Shown for a "near" click: the right referent in the wrong role (an
#: appositive of the answer, a predicate nominal). Not counted as a mistake.
NEAR_FEEDBACK = "Close—but there is a better answer."


class DependencyClickExercise(Exercise):
    """Click the token related to the prompt token by ``relation``."""

    REQUIRED_LAYERS = frozenset({"syntax"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._doc: Any = None
        self._sentence_text: str = ""
        self._prompt_idx: int = 0
        self._answer_idx: int = 0
        self._also: tuple[int, ...] = ()     # as right as the answer (name parts, coordinated)
        self._near: tuple[int, ...] = ()     # right referent, wrong role (appositive, predicate)
        self._relation: str = ""

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        prompt_idx: int,
        answer_idx: int,
        relation: str,
        also: tuple[int, ...] | list[int] = (),
        near: tuple[int, ...] | list[int] = (),
    ) -> None:
        self._sentence_text = sentence
        self._prompt_idx = prompt_idx
        self._answer_idx = answer_idx
        self._also = tuple(also)
        self._near = tuple(near)
        self._relation = relation
        if self.nlp:
            self._doc = self.nlp(sentence)
            self.glue = tuple(dsp.glue_indices(self._doc))
        self._prepared = True

    # -- helpers ---------------------------------------------------------------

    def _tokens(self) -> list[str]:
        if self._doc is not None:
            return dsp.words(self._doc)
        return self._sentence_text.split()

    @property
    def prompt_form(self) -> str:
        return self._tokens()[self._prompt_idx]

    @property
    def answer_form(self) -> str:
        return self._tokens()[self._answer_idx]

    @property
    def correct_indices(self) -> list[int]:
        return [self._answer_idx, *self._also]

    # -- lifecycle -------------------------------------------------------------

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        template = RELATION_PROMPTS.get(self._relation, "{form}")
        return {
            "type": "dep_click",
            "tokens": self._tokens(),
            "prompt_index": self._prompt_idx,
            "relation": self._relation,
            "instruction": template.format(form=self.prompt_form),
            "near_feedback": NEAR_FEEDBACK if self._near else "",
        }

    def evaluate(self, answer: Any) -> ExerciseResult:  # type: ignore[override]
        """``answer`` is a token index (int, or digit string) or a surface form."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        tokens = self._tokens()
        idx: int | None = None
        if isinstance(answer, int):
            idx = answer
        else:
            text = str(answer).strip()
            if text.isdigit():
                idx = int(text)
            else:
                hits = [i for i, t in enumerate(tokens) if fold(t) == fold(text)]
                # A form that occurs more than once: credit it if the expected
                # token is one of them (the learner typed the right word).
                right = [i for i in self.correct_indices if i in hits]
                idx = right[0] if right else (hits[0] if hits else None)

        correct = idx in self.correct_indices
        detail: dict[str, Any] = {
            "relation": self._relation,
            "expected_index": self._answer_idx,
            "received_index": idx,
            "near": idx in self._near,
        }
        if idx is not None and 0 <= idx < len(tokens) and self._doc is not None:
            detail["received_dep"] = str(getattr(self._doc[idx], "dep_", "") or "")
        self._result = ExerciseResult(
            correct=correct,
            expected=self.answer_form,
            received=tokens[idx] if idx is not None and 0 <= idx < len(tokens) else str(answer),
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail=detail,
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {
            "message": NEAR_FEEDBACK if self._result.detail.get("near") else f"Expected: {self.answer_form}",
            "correct": False,
            "near": bool(self._result.detail.get("near")),
            "expected": self.answer_form,
            "expected_index": self._answer_idx,
            "relation": self._relation,
        }
