"""Substrate (``*.machine.json``) -> exercise bank, model-free.

A reading app stamps a text once with LatinCy and freezes the result as a
substrate file: ``{meta, tokens, annotations}`` with per-token morph / lemma /
gloss / entity layers. Everything latincy-learn's generators read off a spaCy
``Doc`` is already in those layers, so this module projects the substrate back
into duck-typed doc objects and reuses the normal generation dispatch — no
spaCy, no model, no re-analysis. This is the "two readers of one substrate"
seam: the viewer renders reading pages from the file, we render drills from it.

House precedent: like ``data/txtd.py`` and ``data/vocab_list.py``, this reads
an external format and imports no viewer code.
"""
from __future__ import annotations

import random
import sys
from typing import Any

from latincy_learn.generation import (
    _CONTENT_POS,
    _MAX_PASSAGE_LEXICON,
    _MIN_CHARS,
    _short_gloss,
    available_types,
    generate_exercises_from_sentences,
    resource_layers,
)

# The types the drill engine (drill_engine.js) can render and a substrate can
# answer. dep_click / who_is_who need the syntax / entity layers (the viewer's
# ``parser`` / ``ner`` components) and are skipped — with a hint — when the
# substrate lacks them. free_translation / semantic_pair / odd_one_out need
# data (PPMI, parallel text, vectors) no substrate carries, so they are not
# defaulted here.
SUBSTRATE_TYPES: tuple[str, ...] = (
    "mc_cloze",
    "morph_parse",
    "double_cloze",
    "dep_click",
    "who_is_who",
    "column_match",
    "match_madness",
    # Textbook-tradition types: syntax ones need the viewer's `parser`
    # component; transform / principal_parts / the full paradigm chart need
    # latincy-lexicon in the build environment. Skipped, with a hint, if not.
    "wh_question",
    "case_function",
    "word_order",
    "form_production",
    "ending_cloze",
    "transform",
    "principal_parts",
    "principal_parts_extended",
    "paradigm_sort",
    "recall",
    "relative_pronoun",
    "free_translation",
    "decline_typed",
    "synopsis",
    "relative_rewrite",
    "participle_rewrite",
    "sentence_tiles",
    # Needs the viewer's `collocation` component (a collocation seed).
    "collocation_pair",
)


class SubstrateMorph:
    """Stands in for spaCy ``MorphAnalysis``: just ``to_dict()``."""

    __slots__ = ("_feats",)

    def __init__(self, feats: dict[str, str]) -> None:
        self._feats = feats

    def to_dict(self) -> dict[str, str]:
        return dict(self._feats)


class SubstrateToken:
    """A token projected from substrate layers.

    Carries exactly the duck-typed surface the generators touch:
    ``.text .lemma_ .pos_ .morph .ent_iob_ .ent_type_ .i .has_vector`` plus,
    when the substrate carries a ``syntax`` layer, ``.dep_ .head .children``
    (spaCy conventions: a root's ``head`` is itself).
    ``has_vector`` is always False, which routes cloze distractor generation
    to the passage-pool path (no vectors exist without a model).
    """

    __slots__ = (
        "text", "lemma_", "pos_", "morph", "ent_iob_", "ent_type_", "i",
        "dep_", "head", "children",
    )

    has_vector = False

    def __init__(
        self,
        *,
        text: str,
        i: int,
        lemma: str = "",
        pos: str = "",
        feats: dict[str, str] | None = None,
        ent_type: str = "",
        ent_iob: str = "O",
        dep: str = "",
    ) -> None:
        self.text = text
        self.i = i
        self.lemma_ = lemma or text.lower()
        self.pos_ = pos
        self.morph = SubstrateMorph(feats or {})
        self.ent_type_ = ent_type
        self.ent_iob_ = ent_iob
        self.dep_ = dep
        self.head: SubstrateToken = self
        self.children: list[SubstrateToken] = []


class SubstrateDoc:
    """A sentence's tokens, iterable/indexable like a spaCy ``Doc``.

    ``collocations``: the viewer ``collocation`` layer's marks inside this
    sentence, ``{"indices", "canonical", "definition", "kind", "ppmi"}``
    (indices sentence-local, ascending).
    """

    __slots__ = ("_tokens", "collocations")

    def __init__(self, tokens: list[SubstrateToken]) -> None:
        self._tokens = list(tokens)
        self.collocations: list[dict[str, Any]] = []

    def __iter__(self):
        return iter(self._tokens)

    def __getitem__(self, idx: int) -> SubstrateToken:
        return self._tokens[idx]

    def __len__(self) -> int:
        return len(self._tokens)

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self._tokens)


class SubstrateNLP:
    """Callable ``sentence string -> SubstrateDoc`` cache standing in for nlp.

    Generators re-call ``nlp(sentence)`` on the exact strings they were handed,
    so every sentence is registered under precisely the join this module
    produces. Unknown strings (e.g. a learner answer re-tokenized during
    evaluation) get a whitespace-split doc with no annotations — never an
    error, and salience 0 means no exercises are generated from them.
    ``misses`` counts those fallbacks; generation itself should never miss.

    ``vocab`` is ``None`` on the substrate path (no vectors exist without a
    model, so distractor generation takes its passage-pool branch); the Doc
    path hands in the real ``doc.vocab``. ``layers`` records which annotation
    layers the registered docs carry (see ``generation.available_types``).
    """

    def __init__(self, vocab: Any = None) -> None:
        self._docs: dict[str, SubstrateDoc] = {}
        self.misses = 0
        self.vocab = vocab
        self.layers: frozenset[str] = frozenset()

    def register(self, sentence: str, doc: SubstrateDoc) -> None:
        self._docs[sentence] = doc

    def __call__(self, text: str) -> SubstrateDoc:
        doc = self._docs.get(text)
        if doc is not None:
            return doc
        self.misses += 1
        return SubstrateDoc(
            [SubstrateToken(text=w, i=j) for j, w in enumerate(text.split())]
        )


def _parse_feats(feats: Any) -> dict[str, str]:
    """``"Case=Nom|Number=Sing"`` -> ``{"Case": "Nom", "Number": "Sing"}``."""
    out: dict[str, str] = {}
    for part in str(feats or "").split("|"):
        if "=" in part:
            key, value = part.split("=", 1)
            if key.strip() and value.strip():
                out[key.strip()] = value.strip()
    return out


def _lemma_tail(body: Any) -> str:
    """A lemma IRI (``https://w3id.org/latincy/lemma/amicitia``) -> ``amicitia``."""
    if not isinstance(body, str) or not body:
        return ""
    return body.rstrip("/").rsplit("/", 1)[-1]


def substrate_layers(machine: dict) -> frozenset[str]:
    """The annotation layers a substrate actually carries (``{"morph", ...}``)."""
    return frozenset(
        str(ann.get("layer"))
        for ann in machine.get("annotations", [])
        if ann.get("layer")
    )


def read_machine(
    machine: dict,
) -> tuple[SubstrateNLP, list[str], dict[str, str], dict[str, str]]:
    """Project a substrate dict into ``(nlp, sentences, lexicon, glosses)``.

    Sentences are grouped by ``sent_id`` in token order and registered in the
    ``nlp`` cache under exactly the space-joined string returned in
    ``sentences`` (plus the full-passage join, so no generation path ever
    falls through to the whitespace fallback). ``lexicon`` is a content-word
    form->lemma map from the lemma layer; ``glosses`` is form->short English
    gloss from the gloss layer — both filtered like ``passage_lexicon`` /
    ``passage_glosses`` so drills behave the same as the model-side path.
    """
    # Per-token layer maps (first annotation per layer wins).
    upos: dict[str, str] = {}
    feats: dict[str, dict[str, str]] = {}
    lemma: dict[str, str] = {}
    gloss: dict[str, str] = {}
    ent_type: dict[str, str] = {}
    ent_iob: dict[str, str] = {}
    dep: dict[str, str] = {}
    head_of: dict[str, str] = {}
    collocations: list[dict] = []

    for ann in machine.get("annotations", []):
        layer = ann.get("layer")
        target = ann.get("target")
        body = ann.get("body")
        if not target:
            continue
        if layer == "morph" and isinstance(body, dict):
            upos.setdefault(target, str(body.get("upos") or ""))
            feats.setdefault(target, _parse_feats(body.get("feats")))
        elif layer == "lemma":
            tail = _lemma_tail(body)
            if tail:
                lemma.setdefault(target, tail)
        elif layer == "gloss":
            if isinstance(body, str) and body.strip():
                gloss.setdefault(target, body.strip())
        elif layer == "syntax" and isinstance(body, dict):
            dep.setdefault(target, str(body.get("deprel") or ""))
            head_id = body.get("head_id")
            if isinstance(head_id, str) and head_id and head_id != target:
                head_of.setdefault(target, head_id)
        elif layer == "collocation":
            collocations.append(ann)
        elif layer == "entity":
            label = body if isinstance(body, str) else ""
            span = ann.get("span") or [target]
            for pos_in_span, member in enumerate(span):
                if label:
                    ent_type.setdefault(member, label)
                    ent_iob.setdefault(member, "B" if pos_in_span == 0 else "I")

    # Group tokens into sentences by sent_id, in token order.
    by_sent: dict[str, list[dict]] = {}
    for tok in sorted(machine.get("tokens", []), key=lambda t: t.get("index", 0)):
        by_sent.setdefault(str(tok.get("sent_id", "")), []).append(tok)

    nlp = SubstrateNLP()
    nlp.layers = substrate_layers(machine)
    sentences: list[str] = []
    where: dict[str, tuple[SubstrateDoc, int]] = {}   # token id -> (its sentence doc, local index)
    lexicon: dict[str, str] = {}
    glosses: dict[str, str] = {}

    for sent_toks in by_sent.values():
        doc_tokens: list[SubstrateToken] = []
        by_id: dict[str, SubstrateToken] = {}
        for j, tok in enumerate(sent_toks):
            tid = tok.get("id", "")
            form = str(tok.get("form", ""))
            t = SubstrateToken(
                text=form,
                i=j,
                lemma=lemma.get(tid, ""),
                pos=upos.get(tid, ""),
                feats=feats.get(tid),
                ent_type=ent_type.get(tid, ""),
                ent_iob=ent_iob.get(tid, "O"),
                dep=dep.get(tid, ""),
            )
            doc_tokens.append(t)
            by_id[tid] = t
        if not doc_tokens:
            continue
        # Syntax: resolve heads within the sentence (a head outside it, or an
        # unknown id, leaves the token a root: head is itself), then children.
        for tok, t in zip(sent_toks, doc_tokens):
            head = by_id.get(head_of.get(tok.get("id", ""), ""))
            if head is not None and head is not t:
                t.head = head
                head.children.append(t)
        doc = SubstrateDoc(doc_tokens)
        for j, tok in enumerate(sent_toks):
            where[tok.get("id", "")] = (doc, j)
        sentence = doc.text
        nlp.register(sentence, doc)
        sentences.append(sentence)

        # Vocab pair sources, filtered like passage_lexicon/passage_glosses.
        for t in doc_tokens:
            form = t.text
            if t.pos_ not in _CONTENT_POS:
                continue
            if not form.isalpha() or len(form) < _MIN_CHARS:
                continue
            lem = t.lemma_
            if (
                len(lexicon) < _MAX_PASSAGE_LEXICON
                and lem.isalpha()
                and len(lem) >= _MIN_CHARS
                and form.lower() != lem.lower()
            ):
                lexicon.setdefault(form, lem)

        for tok, t in zip(sent_toks, doc_tokens):
            raw = gloss.get(tok.get("id", ""), "")
            if not raw or t.pos_ not in _CONTENT_POS:
                continue
            form = t.text
            if not form.isalpha() or len(form) < _MIN_CHARS:
                continue
            if len(glosses) < _MAX_PASSAGE_LEXICON:
                glosses.setdefault(form, _short_gloss(raw))

    # Collocations: a span of >= 2 tokens inside one sentence.
    for ann in collocations:
        members = [where.get(tid) for tid in (ann.get("span") or [])]
        if len(members) < 2 or any(m is None for m in members):
            continue
        docs = {id(m[0]) for m in members}
        if len(docs) != 1:
            continue
        body = ann.get("body")
        members[0][0].collocations.append({
            "indices": sorted(m[1] for m in members),
            "canonical": body if isinstance(body, str) else "",
            "definition": str(ann.get("definition") or ""),
            "kind": str(ann.get("kind") or "collocation"),
            "ppmi": ann.get("ppmi"),
        })

    # Register the full-passage join too: generation's passage_lexicon fallback
    # calls nlp(" ".join(sents)) when no lexicon/glosses were passed — make that
    # a cache hit (with doc-local re-numbered .i) rather than a fallback miss.
    # A one-sentence passage's join *is* that sentence: keep the full parse
    # (heads, children) rather than overwrite it with the flat copy.
    if len(sentences) > 1:
        all_tokens: list[SubstrateToken] = []
        for sentence in sentences:
            for t in nlp(sentence):
                all_tokens.append(
                    SubstrateToken(
                        text=t.text,
                        i=len(all_tokens),
                        lemma=t.lemma_,
                        pos=t.pos_,
                        feats=t.morph.to_dict(),
                        ent_type=t.ent_type_,
                        ent_iob=t.ent_iob_,
                        dep=t.dep_,
                    )
                )
        nlp.register(" ".join(sentences), SubstrateDoc(all_tokens))

    return nlp, sentences, lexicon, glosses


def bank_from_substrate(
    machine: dict,
    *,
    types: list[str] | None = None,
    count_per_type: int = 5,
    seed: Any = None,
    kb: dict[str, dict[str, Any]] | None = None,
    macrons: bool = False,
) -> dict[str, Any]:
    """Build an exercise bank from a substrate dict.

    The model-free sibling of :func:`latincy_learn.bank.bank_from_text`: same
    bank JSON shape (``generated_at`` / ``exercise_count`` / ``exercises``),
    but every annotation is read from the substrate's stamped layers instead
    of a live pipeline.

    Types whose required layers the substrate does not carry are skipped, one
    stderr line each naming the ``reader.toml`` component that would stamp
    the missing layer; the bank's ``layers`` / ``skipped`` keys report the
    same so a build can be audited after the fact.

    Args:
        machine: Parsed ``*.machine.json`` content (``{meta, tokens, annotations}``).
        types: Exercise type names; defaults to :data:`SUBSTRATE_TYPES` (the
            set the drill engine renders and the substrate can answer).
        count_per_type: Target exercises per type.
        seed: Optional ``random.seed`` value for reproducible builds (viewer
            passes a per-section string so re-renders are stable).
        kb: Optional entity knowledge base (``data.kb.load_kb``) for
            who-is-who hints.
        macrons: Show the drills' Latin macronized, read in the context of
            the substrate's sentences (needs the optional macronizer; a no-op
            without it).
    """
    if seed is not None:
        random.seed(seed)

    nlp, sentences, lexicon, glosses = read_machine(machine)
    requested = list(types) if types else list(SUBSTRATE_TYPES)
    layers = nlp.layers | resource_layers()
    ok, skipped = available_types(requested, layers)
    for type_name, why in skipped.items():
        if why["unlock"]:
            hint = f" (add '{why['unlock']}' to reader.toml components)"
        elif why.get("install"):
            hint = f" (install {why['install']})"
        else:
            hint = ""
        print(f"[latincy-learn] skipping {type_name}: substrate lacks "
              f"{', '.join(why['missing'])}{hint}", file=sys.stderr)

    exercises = generate_exercises_from_sentences(
        sentences,
        nlp=nlp,
        types=ok,
        count_per_type=count_per_type,
        lexicon=lexicon,
        glosses=glosses or None,
        kb=kb,
    ) if ok else []
    from latincy_learn.docs import ExerciseSet  # lazy: docs imports this module

    bank = ExerciseSet(exercises=exercises, layers=layers, skipped=skipped).to_bank()
    if macrons:
        from latincy_learn.macrons import macronize_bank

        bank["exercises"] = macronize_bank(bank["exercises"], sentences)
    return bank
