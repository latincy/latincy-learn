"""``latincy_exercises`` spaCy pipeline component.

Registers a ``@Language.factory("latincy_exercises")`` that consumes an
already-parsed ``Doc`` and sets the doc-level extension ``doc._.exercises``
(an :class:`~latincy_learn.docs.ExerciseSet`). It reads the layers upstream
pipes produced — morph / lemma / parser / NER, and ``token._.gloss`` when
latincy-lexicon's ``whitakers_words`` pipe ran — and never runs a model or
loads files itself. The producer-side shape of ``latincy_vocab`` /
``latincy_wsd`` / ``latincy_nel``.

Usage::

    import spacy

    nlp = spacy.load("la_core_web_lg")
    nlp.add_pipe("whitakers_words")       # optional: glosses -> Latin->English drills
    nlp.add_pipe("latincy_exercises", config={"count_per_type": 3})
    doc = nlp("Acrisius, rex Argivorum, filiam Danaen habebat.")
    for name, drills in doc._.exercises.by_type().items():
        print(name, len(drills))
    doc._.exercises.skipped                # what this doc's layers could not answer

The factory is exposed as a ``spacy_factories`` entry point, so
``nlp.add_pipe("latincy_exercises")`` needs no import; importing this module
registers it too. Requires the ``[model]`` extra (spaCy).

(No ``from __future__ import annotations`` here: spaCy validates the factory
signature with pydantic at registration time and needs real annotations, not
strings.)
"""
import weakref
from pathlib import Path
from typing import Any, List, Optional

from spacy.language import Language
from spacy.tokens import Doc

from latincy_learn.docs import exercises_from_doc


def _ensure_doc_extension() -> None:
    if not Doc.has_extension("exercises"):
        Doc.set_extension("exercises", default=None)


@Language.factory(
    "latincy_exercises",
    default_config={"types": None, "count_per_type": 1, "seed": None},
    assigns=["doc._.exercises"],
)
def create_latincy_exercises(
    nlp: Language,
    name: str,
    types: Optional[List[str]],
    count_per_type: int,
    seed: Optional[str],
) -> "LatinExercises":
    return LatinExercises(nlp, name, types, count_per_type, seed)


class LatinExercises:
    """Project ``doc._.exercises`` from a parsed ``Doc``.

    Config knobs are JSON-safe (spaCy serialization): ``types`` (None = every
    type the doc's layers can answer), ``count_per_type``, ``seed``.
    """

    def __init__(
        self,
        nlp: Language,
        name: str,
        types: Optional[List[str]] = None,
        count_per_type: int = 1,
        seed: Optional[str] = None,
    ) -> None:
        _ensure_doc_extension()
        self.name = name
        self._nlp = weakref.ref(nlp)  # weak: avoid an nlp <-> component cycle
        self.types: Optional[List[str]] = list(types) if types else None
        self.count_per_type = int(count_per_type)
        self.seed = seed

    def __call__(self, doc: Doc) -> Doc:
        doc._.exercises = exercises_from_doc(
            doc, types=self.types, count_per_type=self.count_per_type, seed=self.seed,
        )
        return doc

    # -- serialization (config only) ------------------------------------------
    def to_disk(self, path: Any, exclude: Any = ()) -> None:
        import srsly

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        srsly.write_json(
            path / "cfg.json",
            {"types": self.types, "count_per_type": self.count_per_type, "seed": self.seed},
        )

    def from_disk(self, path: Any, exclude: Any = ()) -> "LatinExercises":
        import srsly

        cfg = srsly.read_json(Path(path) / "cfg.json")
        self.types = list(cfg["types"]) if cfg.get("types") else None
        self.count_per_type = int(cfg.get("count_per_type", 1))
        self.seed = cfg.get("seed")
        return self
