"""Paradigm sort: place the forms into the declension / conjugation chart.

D'Ooge §505 "Fill out the following summary of the first declension", as a
board game: chips (the forms) go into a grid (case × number for nouns,
person × number for a verb's tense). Graded by *spelling*, not by chip
identity, so syncretism takes care of itself — ``puellae`` is right in every
cell it fills (gen. sg., dat. sg., nom. pl.).

Two sources for the grid:
- **full** — the whole paradigm from latincy-lexicon, cells the passage
  attests marked as such;
- **attested** — only forms the passage actually uses (no lexicon needed);
  emitted only when the passage fills at least three cells of one lemma.
"""
from __future__ import annotations

import random
from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction
from latincy_learn.text import fold


class ParadigmSortExercise(Exercise):
    """Place each form in its cell of the paradigm grid."""

    TYPE_NAME = "paradigm_sort"
    REQUIRED_LAYERS = frozenset({"morph", "lemma"})
    #: "chips" — place given forms; "type" — write the forms (subclasses).
    MODE = "chips"

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._lemma: str = ""
        self._rows: list[str] = []
        self._cols: list[str] = []
        self._row_feature: str = ""
        self._col_feature: str = ""
        self._cells: dict[str, str] = {}
        self._attested: list[str] = []
        self._fixed: dict[str, str] = {}
        self._source: str = "full"
        self._accepted: dict[str, list[str]] = {}

    def prepare(  # type: ignore[override]
        self,
        lemma: str,
        row_feature: str,
        rows: list[str],
        col_feature: str,
        cols: list[str],
        cells: dict[str, str],
        attested: list[str] | None = None,
        fixed: dict[str, str] | None = None,
        source: str = "full",
        accepted: dict[str, list[str]] | None = None,
    ) -> None:
        """``cells`` maps ``"Row|Col"`` (e.g. ``"Acc|Plur"``) to its form;
        ``fixed`` are the features shared by the whole grid (a verb's tense);
        ``accepted`` lists other spellings graded right in a cell (Gen. Sing.
        ``benefici`` beside ``beneficii``)."""
        if len(cells) < 3:
            raise ValueError("a paradigm grid needs at least three cells")
        self._lemma = lemma
        self._row_feature, self._rows = row_feature, list(rows)
        self._col_feature, self._cols = col_feature, list(cols)
        self._cells = dict(cells)
        self._attested = [c for c in (attested or []) if c in cells]
        self._fixed = dict(fixed or {})
        self._source = source
        self._accepted = {c: list(forms) for c, forms in (accepted or {}).items() if c in cells and forms}
        # Shuffle once here, so present() (and so serialization) is stable.
        self._chips = list(self._cells.values())
        random.shuffle(self._chips)
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        chips = list(self._chips)
        return {
            "type": self.TYPE_NAME,
            "mode": self.MODE,
            "lemma": self._lemma,
            "row_feature": self._row_feature,
            "rows": list(self._rows),
            "col_feature": self._col_feature,
            "cols": list(self._cols),
            "cells": sorted(self._cells),
            "chips": chips,
            "attested": list(self._attested),
            "fixed": dict(self._fixed),
            "instruction": instruction("paradigm_sort"),
        }

    def evaluate(self, answer: Any) -> ExerciseResult:  # type: ignore[override]
        """``answer``: ``{"Row|Col": form}`` for every cell."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        placed = dict(answer or {})
        wrong = sorted(
            c for c, form in self._cells.items()
            if fold(placed.get(c, "")) not in {fold(form), *(fold(a) for a in self._accepted.get(c, ()))}
        )
        correct = not wrong
        self._result = ExerciseResult(
            correct=correct,
            expected=str(self._cells),
            received=str(placed),
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"wrong_cells": wrong, "lemma": self._lemma},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": "Expected: " + ", ".join(f"{c} {self._cells[c]}" for c in self._result.detail["wrong_cells"]),
                "correct": False, "wrong_cells": self._result.detail["wrong_cells"]}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in
                           ("mode", "lemma", "row_feature", "rows", "col_feature", "cols", "cells",
                            "chips", "attested", "fixed", "instruction")}
        base["answer_cells"] = dict(self._cells)
        if self._accepted:
            # Other spellings right in a cell; a grader that reads only answer_cells is stricter, never wrong.
            base["accepted_cells"] = {c: list(forms) for c, forms in self._accepted.items()}
        base["correct_answer"] = ", ".join(f"{c}={f}" for c, f in sorted(self._cells.items()))
        base["metadata"] = {"lemma": self._lemma, "source": self._source}
        return base


class DeclineTypedExercise(ParadigmSortExercise):
    """Write the declension: the chart with typed cells (D'Ooge §§59–94
    "Decline"). Cells the passage attests are given as anchors."""

    TYPE_NAME = "decline_typed"
    REQUIRED_LAYERS = frozenset({"morph", "lemma", "lexicon"})
    MODE = "type"

    def present(self) -> dict[str, Any]:
        out = super().present()
        out["chips"] = []
        out["instruction"] = instruction("decline_typed")
        return out


class SynopsisExercise(ParadigmSortExercise):
    """Write a synopsis: one person and number through every tense, active
    and passive (D'Ooge §339). The attested cell is given."""

    TYPE_NAME = "synopsis"
    REQUIRED_LAYERS = frozenset({"morph", "lemma", "lexicon"})
    MODE = "type"

    def present(self) -> dict[str, Any]:
        out = super().present()
        out["chips"] = []
        out["instruction"] = instruction("synopsis")
        return out
