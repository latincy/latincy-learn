"""Components: what a card exercises, as ``kind:value`` keys.

Cards are generated fresh from each passage, so a card rarely comes round
twice; what recurs is the lemma, the form, the relation. Those are the keys
that tracking and scheduling work on. A key is a plain string:

- ``lemma:rex``            — the word
- ``form:peperit``         — a surface form, where the item records no lemma
  (lemma and form keys are lower case with u for v and i for j: *volo*
  and *uolo* are one key)
- ``feat:Case=Abl``        — a feature value (``feat:Tense=perfect``: tenses
  by their traditional names, whatever convention the card stores)
- ``rel:nsubj``            — a syntactic relation
- ``function:apposition``  — a case function
- ``collocation:uis amicitiae``
- ``type:morph_parse``     — the kind of card itself

A producer can state them outright — a bank item with a ``components`` list
is taken at its word (:func:`stamp` writes that list, and the bank
serializer calls it) — and for items that do not, they are read from the
metadata the serializers already write. Nothing here knows an exercise
class; an item from any producer with the same fields gets the same keys.
"""
from __future__ import annotations

from typing import Any, Iterable

#: Tense spellings met in bank metadata -> the traditional name.
_TENSE = {"Pres": "present", "Imp": "imperfect", "Fut": "future", "Past": "perfect",
          "Pqp": "pluperfect", "FutPerf": "future perfect"}
#: Feature dicts that describe what the card asks for (not merely its target).
_ASKED = ("expected_morph", "target", "want", "target_features")
_LEMMA_KEYS = ("target_lemma", "lemma", "lemma_a", "lemma_b")
_REL_KEYS = ("deprel", "relation")


def _word(value: Any) -> str:
    """A lemma or form as a key: lower case, u for v and i for j, so the
    same word is one key whatever spelling a card shows it in."""
    return str(value).lower().replace("v", "u").replace("j", "i")


def kind_of(key: str) -> str:
    """``"feat:Case=Abl"`` -> ``"feat"``."""
    return key.split(":", 1)[0]


def _feat(feature: str, value: Any) -> str:
    value = str(value)
    if feature == "Tense":
        value = _TENSE.get(value, value)
    return f"feat:{feature}={value}"


def _feats(feats: Any) -> Iterable[str]:
    if isinstance(feats, dict):
        for feature, value in feats.items():
            if feature != "Aspect" and isinstance(value, (str, int)):
                yield _feat(feature, value)


def components(item: dict[str, Any]) -> tuple[str, ...]:
    """The keys a bank item exercises, most specific first, without repeats."""
    out: list[str] = [str(k) for k in item.get("components") or ()]
    meta = item.get("metadata") or {}
    display = item.get("display") or {}

    for k in _LEMMA_KEYS:
        if meta.get(k):
            out.append(f"lemma:{_word(meta[k])}")
    for pair in item.get("pairs") or ():          # match cards: the form met (the right-hand
        form = pair.get("form") if isinstance(pair, dict) else (pair[0] if pair else None)   # side may be a gloss)
        if form:
            out.append(f"form:{_word(form)}")

    for k in _ASKED:
        out.extend(_feats(item.get(k)))
        out.extend(_feats(meta.get(k)))
    if meta.get("feature") and meta.get("to"):    # transform: the feature moved to
        out.append(_feat(str(meta["feature"]), meta["to"]))
    contrast = meta.get("contrast_feature") or display.get("contrast_feature")
    if contrast:                                  # double cloze: both sides of the contrast
        for side in ("morph_a", "morph_b"):
            value = (meta.get(side) or {}).get(contrast)
            if value:
                out.append(_feat(str(contrast), value))

    for k in _REL_KEYS:
        if meta.get(k):
            out.append(f"rel:{meta[k]}")
    if meta.get("function"):
        out.append(f"function:{meta['function']}")
        if meta.get("case"):
            out.append(_feat("Case", meta["case"]))
    if meta.get("canonical"):
        out.append(f"collocation:{meta['canonical']}")

    if item.get("type"):
        out.append(f"type:{item['type']}")
    return tuple(dict.fromkeys(out))


def stamp(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """State each item's keys outright, in place: ``item["components"]``.

    The drill engine schedules on that list as it stands and derives nothing,
    so the Python here stays the one place keys are worked out.
    """
    out = []
    for item in items:
        item["components"] = list(components(item))
        out.append(item)
    return out
