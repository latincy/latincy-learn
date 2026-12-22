"""How a parsed sentence is shown to the learner: spelling, spacing, enclitics.

LatinCy's ``uv_normalizer`` rewrites ``Token.text`` to u-only spelling
(*auus*, *Iouis*) and keeps the passage's own spelling in
``token._.orig_text``; its enclitic splitter makes *que* / *ne* / *ue* tokens
of their own, with no space after the host. Cards show the passage's words:
:func:`surface` is the one source of every learner-visible Latin word, and
:func:`sentence_text` joins tokens with the doc's own whitespace.

A passage printed with u only (no *v* anywhere in it) is shown with *v*
restored by ``latincy_preprocess.normalize_uv`` when that is importable (it
comes with the model, but latincy-learn does not depend on it), and only
where the result keeps the length. Without ``orig_text`` (the model-free
substrate path, test doubles) the text is shown as it is.

Everything is duck-typed: ``token._`` values are read with ``getattr`` and
type-checked, so a ``MagicMock`` token or a substrate token simply reports
no original spelling and no enclitics. Grading never depends on any of this:
answers are compared with :func:`latincy_learn.text.fold`.
"""
from __future__ import annotations

import weakref
from collections import OrderedDict
from typing import Any, Iterable

from latincy_learn.text import fold

#: ``doc.user_data`` keys under which :func:`remember_surface` stores a doc's
#: surface forms and whether its passage prints v.
USER_DATA_KEY = "latincy_learn.surface"
USES_V_KEY = "latincy_learn.uses_v"

#: Enclitics a tokenizer splits off (the model flags them with ``_.is_enclitic``).
ENCLITICS = frozenset({"que", "ne", "ue", "ve"})

_CLOSING = frozenset(",.;:?!)]»")
_OPENING = frozenset("([«")

# Surface forms of docs that carry none in ``user_data``: id -> (weakref, forms).
_CACHE: "OrderedDict[int, tuple[Any, list[str]]]" = OrderedDict()
_CACHE_SIZE = 256


def _ext(token: Any, name: str) -> Any:
    try:
        return getattr(getattr(token, "_", None), name, None)
    except Exception:
        return None


def _text(token: Any) -> str:
    text = getattr(token, "text", "")
    return text if isinstance(text, str) else str(text or "")


def _orig(token: Any) -> str | None:
    value = _ext(token, "orig_text")
    return value if isinstance(value, str) and value else None


def _whitespace(token: Any) -> str | None:
    ws = getattr(token, "whitespace_", None)
    return ws if isinstance(ws, str) else None


def normalize_uv(text: str) -> str:
    """``text`` with v restored (``latincy_preprocess.normalize_uv``), or
    ``text`` as it is when that package is missing, fails, or changes the
    length (offsets must stay 1:1)."""
    try:
        from latincy_preprocess import normalize_uv as _normalize
    except Exception:
        return text
    try:
        out = _normalize(text)
    except Exception:
        return text
    return out if isinstance(out, str) and len(out) == len(text) else text


def uses_v(tokens: Iterable[Any]) -> bool | None:
    """Does the passage print v? None when no token carries an original
    spelling (nothing to tell by)."""
    seen = False
    for t in tokens:
        orig = _orig(t)
        if orig is None:
            continue
        seen = True
        if "v" in orig or "V" in orig:
            return True
    return False if seen else None


def surface_forms(doc: Any, *, passage_uses_v: bool | None = None) -> list[str]:
    """The learner-visible spelling of every token of ``doc``, in order.

    The original spelling where the model kept one (the host of a split
    enclitic carries the whole word; the enclitic gets the rest of it).
    Where it kept none, and throughout a u-only passage, v is restored by
    :func:`normalize_uv`. ``passage_uses_v`` is the passage's verdict (see
    :func:`uses_v`); without it ``doc`` is judged by itself, and a doc with
    no original spelling at all (no model, a test double) keeps its text.
    """
    tokens = list(doc)
    texts = [_text(t) for t in tokens]
    out = list(texts)
    resolved = [False] * len(tokens)
    any_orig = False
    for i, t in enumerate(tokens):
        orig = _orig(t)
        if orig is None:
            continue
        any_orig = True
        n = len(texts[i])
        # A misaligned original (another word) is no spelling of this token.
        if len(orig) >= n and fold(orig[:n]) == fold(texts[i]):
            rest = orig[n:]
            split = bool(rest) and i + 1 < len(tokens) and _orig(tokens[i + 1]) is None \
                and fold(rest) == fold(texts[i + 1])
            # The enclitic splitter writes back the word as the model spells
            # it (uirumque for virumque): without a v it is no evidence.
            if split and orig == texts[i] + texts[i + 1]:
                continue
            out[i], resolved[i] = orig[:n], True
            if split:
                out[i + 1], resolved[i + 1] = rest, True
    if passage_uses_v is None:
        if not any_orig:
            return out
        passage_uses_v = bool(uses_v(tokens))
    # A u-only passage is respelled throughout; a passage printed with v only
    # where the model lost the original (its alignment can drift: then every
    # later token of the doc has none).
    todo = [i for i in range(len(tokens)) if not (passage_uses_v and resolved[i])]
    if not todo or not any(c in "uU" for i in todo for c in out[i]):
        return out
    spans: list[tuple[int, int]] = []
    running = ""
    for i, t in enumerate(tokens):
        spans.append((len(running), len(running) + len(out[i])))
        running += out[i] + (" " if _whitespace(t) else "")
    restored = normalize_uv(running)
    if restored == running:
        return out
    for i in todo:
        a, b = spans[i]
        if fold(restored[a:b]) == fold(out[i]):
            out[i] = restored[a:b]
    return out


def remember_surface(doc: Any, *, passage_uses_v: bool | None = None) -> None:
    """Store ``doc``'s surface forms in its ``user_data`` (a doc this package
    made, e.g. a sentence copy): the passage, not the sentence, decides
    whether v is restored."""
    user_data = getattr(doc, "user_data", None)
    if isinstance(user_data, dict):
        user_data[USER_DATA_KEY] = surface_forms(doc, passage_uses_v=passage_uses_v)
        if passage_uses_v is not None:
            user_data[USES_V_KEY] = bool(passage_uses_v)


def _forms_of(doc: Any) -> list[str] | None:
    user_data = getattr(doc, "user_data", None)
    if not isinstance(user_data, dict):
        return None              # not a spaCy doc (substrate, test double)
    forms = user_data.get(USER_DATA_KEY)
    if isinstance(forms, list):
        return forms
    hit = _CACHE.get(id(doc))
    if hit is not None and hit[0]() is doc:
        _CACHE.move_to_end(id(doc))
        return hit[1]
    forms = surface_forms(doc)
    try:
        _CACHE[id(doc)] = (weakref.ref(doc), forms)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    except TypeError:
        pass
    return forms


def surface(token: Any) -> str:
    """The word as the learner sees it (``avus`` for the model's ``auus``)."""
    text = _text(token)
    forms = _forms_of(getattr(token, "doc", None))
    i = getattr(token, "i", None)
    if forms and isinstance(i, int) and 0 <= i < len(forms) and fold(forms[i]) == fold(text):
        return forms[i]
    return text


def words(tokens: Iterable[Any]) -> list[str]:
    """:func:`surface` of each token: a card's ``tokens`` list."""
    return [surface(t) for t in tokens]


def prints_v(doc: Any) -> bool:
    """Is ``doc`` shown with v? (Its passage's verdict when :func:`remember_surface`
    stored one; else whether any of its words is shown with a v.)"""
    user_data = getattr(doc, "user_data", None)
    if isinstance(user_data, dict) and isinstance(user_data.get(USES_V_KEY), bool):
        return user_data[USES_V_KEY]
    try:
        return any("v" in w.lower() for w in words(doc))
    except TypeError:
        return False


def spell_like(doc: Any, word: str) -> str:
    """``word`` (a lemma: the model writes them u-only) in the spelling
    ``doc`` is shown in: v restored when it prints v, as it is otherwise."""
    if not word or not isinstance(word, str) or ("u" not in word and "U" not in word):
        return word
    return normalize_uv(word) if prints_v(doc) else word


# -- enclitics --------------------------------------------------------------------


def is_glued(tokens: list[Any], k: int) -> bool:
    """Is ``tokens[k]`` an enclitic written onto the word before it?

    The model says so with ``_.is_enclitic`` (and no space after the host);
    without that flag, a *que* / *ne* / *ue* that follows a host with empty
    ``whitespace_`` counts.
    """
    if k <= 0 or k >= len(tokens):
        return False
    if _whitespace(tokens[k - 1]) != "":
        return False
    if not any(c.isalnum() for c in _text(tokens[k - 1])):
        return False
    flag = _ext(tokens[k], "is_enclitic")
    if isinstance(flag, bool):
        return flag
    return fold(_text(tokens[k])) in ENCLITICS


def glue_indices(tokens: Iterable[Any]) -> list[int]:
    """Indices of the tokens attached to the one before them (``display.glue``)."""
    toks = list(tokens)
    return [k for k in range(len(toks)) if is_glued(toks, k)]


def in_compound(tokens: list[Any], k: int) -> bool:
    """``tokens[k]`` is an enclitic or carries one: blanking it would put a
    gap inside a written word ("______que")."""
    return is_glued(tokens, k) or is_glued(tokens, k + 1)


def merged_words(tokens: Iterable[Any]) -> list[str]:
    """Surface forms with each enclitic joined to its host ("virumque"):
    one entry per written word (and per punctuation mark)."""
    toks = list(tokens)
    out: list[str] = []
    for k, t in enumerate(toks):
        if out and is_glued(toks, k):
            out[-1] += surface(t)
        else:
            out.append(surface(t))
    return out


# -- joining -----------------------------------------------------------------------


def _is_closing(text: str) -> bool:
    return bool(text) and all(c in _CLOSING for c in text)


def _default_space(left: str, right: str) -> str:
    if _is_closing(right) or (left and all(c in _OPENING for c in left)):
        return ""
    return " "


def _space(token: Any, nxt: Any, right_text: str, left_text: str) -> str:
    """The space between two tokens: the doc's own when they are neighbors in
    it, else one space (none before closing punctuation)."""
    ws = _whitespace(token)
    i, j = getattr(token, "i", None), getattr(nxt, "i", None)
    if ws is not None and isinstance(i, int) and isinstance(j, int) and j == i + 1:
        return " " if ws else ""
    return _default_space(left_text, right_text)


def sentence_text(tokens: Iterable[Any], replace: dict[int, str] | None = None) -> str:
    """The tokens as running text in their surface spelling, spaced as the doc
    spaces them; ``replace`` maps a token's ``.i`` to what stands in its
    place (a blank, a gloss). Without ``whitespace_`` (substrate tokens),
    one space between words and none before punctuation."""
    toks = list(tokens)
    shown = [
        replace[t.i] if replace and getattr(t, "i", None) in replace else surface(t)
        for t in toks
    ]
    out = ""
    for k, text in enumerate(shown):
        if k:
            out += _space(toks[k - 1], toks[k], text, shown[k - 1])
        out += text
    return out.strip()


def join_tokens(tokens: list[str], glue: Iterable[int] = ()) -> str:
    """A card's ``tokens`` list (strings) as running text: punctuation and the
    ``glue`` indices attached to the word before them."""
    attached = set(glue)
    out = ""
    for k, w in enumerate(tokens):
        if k and k not in attached:
            out += _default_space(tokens[k - 1], w)
        out += w
    return out


def lower_first(word: str) -> str:
    """``Tum`` -> ``tum`` (a sentence-initial capital is not part of the word)."""
    return word[:1].lower() + word[1:] if word[:1].isupper() else word
