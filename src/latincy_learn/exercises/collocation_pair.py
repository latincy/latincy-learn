"""Collocation pair: blank both words of a collocation the edition marks.

The substrate-side twin of ``semantic_pair``. Where ``semantic_pair`` finds
its pair through corpus PPMI data (``vocab_data``), this reads the
latincy-viewer ``collocation`` layer: lemma pairs bound tighter than chance
and/or lexicalized in a dictionary (*toga virilis*, *tribunus plebis*),
stamped on the passage by the viewer's ``collocation`` component. Both
words are blanked; each blank's distractors are passage words of the same
part of speech and the same case and number, so grammar alone cannot pick
the answer — the pairing has to be known.

Rendered by the engine's double-blank card.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.exercises.semantic_pair_cloze import SemanticPairClozeExercise


class CollocationPairExercise(SemanticPairClozeExercise):
    """Fill both words of a marked collocation."""

    TYPE_NAME = "collocation_pair"
    REQUIRED_LAYERS = frozenset({"collocation"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._canonical: str = ""
        self._definition: str = ""
        self._kind: str = ""

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_a_idx: int,
        target_b_idx: int,
        options_a: list[str] | None = None,
        options_b: list[str] | None = None,
        ppmi_score: float = 0.0,
        canonical: str = "",
        definition: str = "",
        kind: str = "",
    ) -> None:
        super().prepare(sentence, target_a_idx, target_b_idx, options_a, options_b, ppmi_score)
        self._canonical, self._definition, self._kind = canonical, definition, kind

    def present(self) -> dict[str, Any]:
        out = super().present()
        out["type"] = "collocation_pair"
        return out

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {k: presentation[k] for k in ("sentence", "options_a", "options_b", "instruction")}
        base["correct_answer_a"] = self._target_a
        base["correct_answer_b"] = self._target_b
        base["correct_answer"] = f"{self._target_a}|{self._target_b}"
        base["metadata"] = {"canonical": self._canonical, "definition": self._definition,
                            "kind": self._kind, "ppmi_score": self._ppmi_score}
        return base
