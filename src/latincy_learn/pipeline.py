"""The plaintext front door: ``ExercisePipeline(config).process(text)``.

The latincy-vocab ``VocabPipeline`` shape, for exercises: owns the spaCy
model (loaded lazily, with latincy-lexicon's ``whitakers_words`` appended
when ``use_glosses`` is set and the package is installed) and shares the
Doc-pure :func:`~latincy_learn.docs.exercises_from_doc` core with the
``latincy_exercises`` component. Importing this module needs no spaCy; the
first ``.process`` / ``.nlp`` does.

Usage::

    from latincy_learn import ExerciseConfig, ExercisePipeline

    pipe = ExercisePipeline(ExerciseConfig(count_per_type=3))
    drills = pipe.process(open("passage.txt").read())
    drills.to_json()                      # the bank the drill engine mounts
    drills.by_type()["dep_click"]
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from latincy_learn.data.kb import load_kb
from latincy_learn.docs import ExerciseSet, exercises_from_doc


@dataclass
class ExerciseConfig:
    """Knobs for :class:`ExercisePipeline`."""

    spacy_model: str = "la_core_web_lg"
    types: tuple[str, ...] | None = None     # None = everything the layers allow
    count_per_type: int = 1
    use_glosses: bool = True                 # add whitakers_words if installed
    seed: str | None = None
    kb_path: str | Path | None = None        # entity JSONL for who-is-who hints


class ExercisePipeline:
    """Text -> spaCy (+ ``whitakers_words``) -> :class:`ExerciseSet`."""

    def __init__(self, config: ExerciseConfig | None = None) -> None:
        self.config = config if config is not None else ExerciseConfig()
        self._nlp: Any = None
        self._kb: dict[str, dict[str, Any]] | None = None

    @property
    def nlp(self) -> Any:
        """The loaded model (first access loads it; needs the ``[model]`` extra)."""
        if self._nlp is None:
            from latincy_learn._model import require_spacy
            from latincy_learn.generation import ensure_whitakers

            spacy = require_spacy()
            self._nlp = spacy.load(self.config.spacy_model)
            if self.config.use_glosses:
                ensure_whitakers(self._nlp)
        return self._nlp

    @property
    def kb(self) -> dict[str, dict[str, Any]] | None:
        if self._kb is None and self.config.kb_path:
            self._kb = load_kb(self.config.kb_path)
        return self._kb

    def process(self, text: str) -> ExerciseSet:
        """Analyze ``text`` once and project every requested exercise type."""
        return exercises_from_doc(
            self.nlp(text),
            types=self.config.types,
            count_per_type=self.config.count_per_type,
            seed=self.config.seed,
            kb=self.kb,
        )
