"""Doc-pure core: an already-parsed spaCy ``Doc`` -> :class:`ExerciseSet`.

The latincy-vocab shape, for exercises. ``build_vocab_list(doc)`` is the
Doc-pure heart that both the ``latincy_vocab`` component and ``VocabPipeline``
share; :func:`exercises_from_doc` is the same seam here — the
``latincy_exercises`` component (``component.py``) and
:class:`~latincy_learn.pipeline.ExercisePipeline` both call it, and neither
re-runs the model.

How it avoids re-analysis: the generators call ``nlp(sentence)`` on each
sentence string they are handed, so the doc is split into per-sentence docs
(``Span.as_doc()``, a copy with no model call) and registered in a
:class:`~latincy_learn.data.substrate.SubstrateNLP` cache under exactly those
strings. The substrate adapter uses the same cache class, so the model path
and the modelless path share one dispatch. spaCy is never imported here —
everything is duck-typed, and the module stays stdlib-only.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from latincy_learn.base import Exercise
from latincy_learn.bank import bank_type, serialize_exercises
from latincy_learn.data.substrate import SubstrateNLP
from latincy_learn.display import remember_surface, uses_v
from latincy_learn.generation import (
    ALL_TYPES,
    available_types,
    generate_exercises_from_sentences,
    passage_glosses,
    passage_lexicon,
    resource_layers,
)

# spaCy ``Doc.has_annotation`` attribute -> substrate layer name.
_ANNOTATION_LAYERS: tuple[tuple[str, str], ...] = (
    ("MORPH", "morph"),
    ("POS", "morph"),
    ("LEMMA", "lemma"),
    ("DEP", "syntax"),
    ("ENT_IOB", "entity"),
)


@dataclass
class ExerciseSet:
    """The exercises projected from one input, plus what could not be.

    The analogue of latincy-vocab's ``VocabList``: iterable, groupable, and
    exportable as the same bank JSON the drill engine and the API consume.
    ``layers`` are the annotation layers the input carried; ``skipped`` maps
    each requested-but-unavailable type to ``{"missing": [...], "unlock": ...}``
    (see :func:`latincy_learn.generation.available_types`).
    """

    exercises: list[Exercise] = field(default_factory=list)
    layers: frozenset[str] = frozenset()
    skipped: dict[str, dict[str, Any]] = field(default_factory=dict)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __iter__(self) -> Iterator[Exercise]:
        return iter(self.exercises)

    def __len__(self) -> int:
        return len(self.exercises)

    def __getitem__(self, idx: int) -> Exercise:
        return self.exercises[idx]

    @staticmethod
    def type_of(exercise: Exercise) -> str:
        """The bank type name of an exercise (``mc_cloze``, ``dep_click``, ...)."""
        return bank_type(exercise)

    def types(self) -> list[str]:
        """Type names present, in first-seen order."""
        seen: list[str] = []
        for ex in self.exercises:
            name = self.type_of(ex)
            if name not in seen:
                seen.append(name)
        return seen

    def by_type(self) -> dict[str, list[Exercise]]:
        out: dict[str, list[Exercise]] = {}
        for ex in self.exercises:
            out.setdefault(self.type_of(ex), []).append(ex)
        return out

    def to_dicts(self) -> list[dict[str, Any]]:
        """Serialized exercises with stable typed ids (the bank's ``exercises``)."""
        return serialize_exercises(self.exercises)

    def to_bank(self) -> dict[str, Any]:
        """The bank JSON shape every consumer reads (engine, API, viewer)."""
        serialized = self.to_dicts()
        return {
            "generated_at": self.generated_at,
            "exercise_count": len(serialized),
            "exercises": serialized,
            "layers": sorted(self.layers),
            "skipped": dict(self.skipped),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_bank(), indent=indent, ensure_ascii=False)


def doc_layers(doc: Any) -> frozenset[str]:
    """The annotation layers a parsed doc carries, in substrate layer names.

    ``morph`` / ``lemma`` / ``syntax`` / ``entity`` come from
    ``doc.has_annotation``; ``gloss`` when some token carries a ``gloss``
    extension value (latincy-lexicon's ``whitakers_words``); ``vectors`` when
    the vocab holds a non-empty vector table. Every probe is guarded, so a
    bare or duck-typed doc simply reports fewer layers.
    """
    layers: set[str] = set()
    has = getattr(doc, "has_annotation", None)
    if callable(has):
        for attr, layer in _ANNOTATION_LAYERS:
            try:
                if has(attr):
                    layers.add(layer)
            except Exception:
                continue
    try:
        for token in doc:
            if token.has_extension("gloss") and token._.gloss:
                layers.add("gloss")
                break
    except Exception:
        pass
    try:
        shape = doc.vocab.vectors.shape
        if shape and int(shape[0]) > 0:
            layers.add("vectors")
    except Exception:
        pass
    return frozenset(layers)


def doc_cache(doc: Any) -> tuple[SubstrateNLP, list[str]]:
    """Register a doc's sentences in a string->doc cache; return it + the strings.

    Each sentence is registered as its own doc (``Span.as_doc``, so token
    indices are sentence-local as the generators expect) under its stripped
    text; the whole doc is registered under the space-join of those strings,
    which is what the passage-level helpers ask for. No model call is made.
    """
    cache = SubstrateNLP(vocab=getattr(doc, "vocab", None))
    cache.layers = doc_layers(doc)
    sentences: list[str] = []
    try:
        spans = list(doc.sents)
    except Exception:
        spans = []
    if not spans:
        spans = [doc]
    # Whether the passage prints v is the passage's to say, not a sentence's:
    # each copy is told, so a sentence without a v-word is not respelled.
    try:
        passage_v = uses_v(doc)
    except TypeError:
        passage_v = None
    for span in spans:
        text = str(getattr(span, "text", "") or "").strip()
        if not text:
            continue
        as_doc = getattr(span, "as_doc", None)
        sent_doc = span
        if callable(as_doc):
            try:
                sent_doc = as_doc(copy_user_data=True)
            except TypeError:
                sent_doc = as_doc()
            remember_surface(sent_doc, passage_uses_v=passage_v)
        cache.register(text, sent_doc)
        sentences.append(text)
    if sentences:
        cache.register(" ".join(sentences), doc)
    return cache, sentences


def exercises_from_doc(
    doc: Any,
    *,
    types: list[str] | tuple[str, ...] | None = None,
    count_per_type: int = 1,
    vocab_data: Any = None,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
    seed: Any = None,
    kb: dict[str, dict[str, Any]] | None = None,
) -> ExerciseSet:
    """Project exercises from an already-parsed doc — the Doc-pure core.

    Args:
        doc: A spaCy ``Doc`` (or anything duck-typed like one: iterable tokens,
            ``.sents``, ``.has_annotation``, ``.vocab``).
        types: Exercise type names to attempt; defaults to every registered
            type, filtered by what the doc's layers can answer.
        count_per_type: Target exercises per type.
        vocab_data: Optional :class:`~latincy_learn.data.vocabulary.VocabularyData`
            (adds the ``ppmi`` pseudo-layer for collocation drills).
        lexicon / glosses: Optional explicit form->lemma / form->gloss maps;
            derived from the doc's own content words when omitted.
        seed: Optional ``random.seed`` value for reproducible output.
        kb: Optional entity knowledge base (``data.kb.load_kb``).
    """
    if seed is not None:
        random.seed(seed)
    cache, sentences = doc_cache(doc)
    layers = set(cache.layers) | resource_layers()
    if vocab_data is not None:
        layers.add("ppmi")
    if glosses:
        layers.add("gloss")

    requested = list(types) if types else list(ALL_TYPES)
    ok, skipped = available_types(requested, layers)
    exercises: list[Exercise] = []
    if ok and sentences:
        text = " ".join(sentences)
        lex = lexicon if lexicon is not None else passage_lexicon(cache, text)
        gl = glosses if glosses is not None else (passage_glosses(cache, text) or None)
        exercises = generate_exercises_from_sentences(
            sentences,
            nlp=cache,
            vocab_data=vocab_data,
            types=ok,
            count_per_type=count_per_type,
            lexicon=lex,
            glosses=gl,
            kb=kb,
        )
    return ExerciseSet(exercises=exercises, layers=frozenset(layers), skipped=skipped)
