"""Macronized display: show a bank's Latin with long vowels marked.

latincy-macronizer restores macrons with a character-level model. Macrons
depend on context (*puella* nominative, *puellā* ablative), so each passage
sentence is macronized whole and its tokens read off the result; a drill's
Latin is then rewritten word by word, preferring the reading from the
sentence the drill was made from, then the passage's most frequent reading
of that form. Words the passage never uses (generated forms, distractors
from elsewhere) are left as they are.

Display only: graders fold macrons away (``text.fold`` and the engine's
``fold``), and option / answer pairs are rewritten by the same function, so
a learner answering without macrons is still right. Only Latin-bearing
fields are touched (``LATIN_FIELDS``); English glosses and answers are not,
and the paradigm charts — generated forms the passage mostly lacks — are
left whole rather than half-marked.

Optional: ``available()`` is False without latincy-macronizer, and
:func:`macronize_bank` then returns the bank unchanged.
"""
from __future__ import annotations

import copy
import functools
import re
import unicodedata
from collections import Counter
from typing import Any, Callable, Iterable

#: Display keys whose values are Latin (strings or lists of strings).
LATIN_DISPLAY = frozenset({
    "tokens", "sentence", "options", "options_a", "options_b", "tiles", "source",
    "question", "form", "l2_column",
})
#: Top-level keys whose values are Latin, for types that answer in Latin.
LATIN_TOP = frozenset({"correct_answer", "correct_answer_a", "correct_answer_b", "words"})
#: Types answered in English (or in feature labels): answers stay as they are.
ENGLISH_ANSWERS = frozenset({"free_translation", "column_match", "match_madness", "case_function",
                             "morph_parse"})
#: Types whose ``options`` are English labels, not Latin.
ENGLISH_OPTIONS = frozenset({"case_function"})
#: Generated paradigm charts: left unmarked rather than half-marked.
SKIP_TYPES = frozenset({"paradigm_sort", "decline_typed", "synopsis"})

_WORD = re.compile(r"(?<![_\w])([^\W\d_]+)(?![_\w])")
_MACRON = "̄"


def available() -> bool:
    try:
        import latincy_macronizer  # noqa: F401
    except ImportError:
        return False
    return True


@functools.lru_cache(maxsize=1)
def default_macronizer() -> Callable[[str], str] | None:
    """latincy-macronizer's ``Macronizer().macronize``, loaded once (or None)."""
    if not available():
        return None
    from latincy_macronizer import Macronizer

    return Macronizer().macronize


def strip_macrons(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", nfd.replace(_MACRON, ""))


def _read_tokens(tokens: list[str], macronized: str) -> list[str] | None:
    """Cut a macronized sentence back into its tokens (None if it drifted)."""
    mac = unicodedata.normalize("NFC", macronized)
    text = " ".join(tokens)
    if strip_macrons(mac) != text or len(mac) != len(text):
        return None
    out, pos = [], 0
    for tok in tokens:
        out.append(mac[pos:pos + len(tok)])
        pos += len(tok) + 1
    return out


class Macrons:
    """The passage's in-context macron readings, applied to drills."""

    def __init__(
        self,
        sentences: Iterable[list[str] | str],
        macronize: Callable[[str], str],
    ) -> None:
        self._macronize = macronize
        self._cache: dict[str, dict[str, str]] = {}
        self.contexts: list[dict[str, str]] = []
        counts: dict[str, Counter] = {}
        for sent in sentences:
            ctx = self.context(sent.split() if isinstance(sent, str) else list(sent))
            if not ctx:
                continue
            for plain, mac in ctx.items():
                counts.setdefault(plain, Counter())[mac] += 1
            self.contexts.append(ctx)
        self.common = {plain: c.most_common(1)[0][0] for plain, c in counts.items()}

    def context(self, tokens: list[str]) -> dict[str, str]:
        """``plain token -> macronized`` for one token sequence, read in context."""
        key = " ".join(tokens)
        if key not in self._cache:
            try:
                marked = _read_tokens(tokens, self._macronize(key)) if tokens else None
            except Exception:
                marked = None
            ctx: dict[str, str] = {}
            for plain, mac in zip(tokens, marked or []):
                ctx.setdefault(plain, mac)
            self._cache[key] = ctx
        return self._cache[key]

    def _local(self, exercise: dict[str, Any]) -> dict[str, str]:
        """In-context readings for this drill: its own sentence (which a
        rewrite or a blank may have changed from the passage's) first, then
        the passage sentence sharing most words with it."""
        local: dict[str, str] = {}
        display = exercise.get("display") or {}
        for key in ("source", "tokens", "sentence"):
            value = display.get(key)
            tokens = value.split() if isinstance(value, str) else value
            if isinstance(tokens, list) and all(isinstance(t, str) for t in tokens):
                for plain, mac in self.context(tokens).items():
                    local.setdefault(plain, mac)
        words = set()
        for value in _latin_values(exercise):
            words.update(_WORD.findall(value))
        best, score = {}, 0
        for ctx in self.contexts:
            s = len(words & ctx.keys())
            if s > score:
                best, score = ctx, s
        for plain, mac in best.items():
            local.setdefault(plain, mac)
        return local

    def word(self, w: str, local: dict[str, str] | None = None) -> str:
        for table in (local or {}, self.common):
            if w in table:
                return table[w]
        low = w.lower()
        for table in (local or {}, self.common):
            if low in table:
                mac = table[low]
                return mac[:1].upper() + mac[1:] if w[:1].isupper() else mac
        return w

    def text(self, s: str, local: dict[str, str] | None = None) -> str:
        return _WORD.sub(lambda m: self.word(m.group(1), local), s)

    def apply(self, exercise: dict[str, Any]) -> dict[str, Any]:
        """A copy of ``exercise`` with its Latin macronized."""
        if exercise.get("type") in SKIP_TYPES:
            return exercise
        out = copy.deepcopy(exercise)
        local = self._local(exercise)
        conv = functools.partial(_convert, f=lambda s: self.text(s, local))
        display = out.get("display") or {}
        for key in LATIN_DISPLAY & display.keys():
            if key == "options" and out.get("type") in ENGLISH_OPTIONS:
                continue
            display[key] = conv(display[key])
        if out.get("type") not in ENGLISH_ANSWERS:
            for key in LATIN_TOP & out.keys():
                out[key] = conv(out[key])
        for pair in out.get("pairs") or []:
            if isinstance(pair, dict) and "form" in pair:
                pair["form"] = conv(pair["form"])
        return out


def _convert(value: Any, f: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return f(value)
    if isinstance(value, list):
        return [_convert(v, f) for v in value]
    return value


def _latin_values(exercise: dict[str, Any]) -> Iterable[str]:
    display = exercise.get("display") or {}
    for key in LATIN_DISPLAY & display.keys():
        if key == "options" and exercise.get("type") in ENGLISH_OPTIONS:
            continue
        v = display[key]
        yield from ([v] if isinstance(v, str) else [x for x in v if isinstance(x, str)] if isinstance(v, list) else [])


def macronize_bank(
    exercises: list[dict[str, Any]],
    sentences: Iterable[list[str] | str],
    macronize: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """``exercises`` (serialized) with their Latin macronized, read in the
    context of ``sentences`` (the passage, as token lists or space-joined
    strings). Unchanged when no macronizer is available."""
    fn = macronize or default_macronizer()
    if fn is None:
        return exercises
    m = Macrons(sentences, fn)
    return [m.apply(ex) for ex in exercises]
