"""Metrics: how a bank is distributed, and how a learner is doing."""
from __future__ import annotations

import math
from collections import Counter
from statistics import median
from typing import Any, Iterable, Sequence

from latincy_learn.dynamics.attempts import Attempt
from latincy_learn.dynamics.components import components, kind_of

#: Bank type names that differ from the catalog's.
_CATALOG_NAME = {"cloze_mc": "mc_cloze", "free_response_cloze": "free_response",
                 "semantic_pair_cloze": "semantic_pair"}
_CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN", "AUX", "PRON"})


def evenness(counts: Counter | dict[str, int]) -> float:
    """Normalized entropy: 1.0 when every class has the same count, 0.0 when one has all."""
    total = sum(counts.values())
    if total == 0 or len(counts) < 2:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts.values() if c)
    return round(h / math.log(len(counts)), 4)


def bank_distribution(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts by type, family and component kind, with the evenness of each."""
    from latincy_learn import catalog

    family = {e.name: e.family for e in catalog.entries()}
    by_type = Counter(str(i.get("type", "")) for i in items)
    by_family = Counter(family.get(_CATALOG_NAME.get(t, t), "other") for t in by_type.elements())
    by_kind: dict[str, Counter] = {}
    for item in items:
        for key in components(item):
            kind = kind_of(key)
            if kind != "type":
                by_kind.setdefault(kind, Counter())[key.split(":", 1)[1]] += 1
    return {
        "n": len(items),
        "by_type": dict(by_type.most_common()),
        "by_family": dict(by_family.most_common()),
        "by_component": {k: dict(c.most_common()) for k, c in sorted(by_kind.items())},
        "evenness": {"type": evenness(by_type), "family": evenness(by_family),
                     **{k: evenness(c) for k, c in sorted(by_kind.items())}},
    }


def passage_components(doc: Any) -> Counter:
    """What a passage offers: lemma and feature keys of its content words, with counts.

    Works on a spaCy ``Doc`` or the substrate's stand-in (``pos_``, ``lemma_``, ``morph``).
    """
    from latincy_learn.dynamics.components import _feats

    out: Counter = Counter()
    for token in doc:
        if getattr(token, "pos_", "") not in _CONTENT_POS:
            continue
        lemma = str(getattr(token, "lemma_", "") or "").lower()
        if lemma:
            out[f"lemma:{lemma}"] += 1
        feats = {f: v for f, v in token.morph.to_dict().items() if f != "VerbForm"}   # a prior, never asked
        if "Tense" in feats:
            from latincy_learn.exercises.morph_parse import traditional_tense

            feats = {**feats, "Tense": traditional_tense(feats) or feats["Tense"]}
        out.update(_feats(feats))
    return out


def coverage(items: Sequence[dict[str, Any]], universe: Iterable[str]) -> dict[str, Any]:
    """How much of ``universe`` (keys, e.g. :func:`passage_components`) the bank exercises."""
    asked = {k for item in items for k in components(item)}
    by_kind: dict[str, dict[str, Any]] = {}
    for key in dict.fromkeys(universe):
        row = by_kind.setdefault(kind_of(key), {"covered": 0, "total": 0, "missing": []})
        row["total"] += 1
        if key in asked:
            row["covered"] += 1
        else:
            row["missing"].append(key.split(":", 1)[1])
    for row in by_kind.values():
        row["share"] = round(row["covered"] / row["total"], 4) if row["total"] else 0.0
    return by_kind


def _summary(attempts: list[Attempt]) -> dict[str, Any]:
    n = len(attempts)
    return {"n": n, "clean": round(sum(a.correct for a in attempts) / n, 4),
            "mistakes": round(sum(a.mistakes for a in attempts) / n, 4),
            "median_ms": median(a.ms for a in attempts)}


def performance(attempts: Iterable[Attempt]) -> dict[str, Any]:
    """Clean rate, mean mistakes and median time: overall, by type, by component, by error."""
    attempts = list(attempts)
    if not attempts:
        return {"n": 0, "by_type": {}, "by_component": {}, "by_error": {}}
    by_type: dict[str, list[Attempt]] = {}
    by_key: dict[str, list[Attempt]] = {}
    for a in attempts:
        by_type.setdefault(a.type, []).append(a)
        for key in a.components:
            if kind_of(key) != "type":
                by_key.setdefault(key, []).append(a)
    return {
        **_summary(attempts),
        "by_type": {t: _summary(v) for t, v in sorted(by_type.items())},
        "by_component": {k: _summary(v) for k, v in sorted(by_key.items())},
        "by_error": dict(Counter(a.error for a in attempts if a.error).most_common()),
    }
