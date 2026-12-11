"""Adapter for latincy-vocab output → exercise inputs.

latincy-vocab and latincy-learn share a philosophy (``text -> structured
output``, produce-once, passage-rooted) but stay **code-independent**: nothing
here imports latincy-vocab. This is a pure *data contract* over its JSON export
(``VocabEntry.to_dict()``), so a vocab list produced anywhere — same machine,
another service, a checked-in file — can feed the exercise generator with real
citation forms and dictionary glosses.

Expected latincy-vocab entry shape (only these keys are read; extras ignored)::

    {
      "lemma": "amicus",
      "display_lemma": "amicus",
      "headword": "amicus, amici, m.",   # citation form, when available
      "glosses": ["friend", "ally"],
      "forms_seen": ["amicus", "amicum", "amici", "amicis"],
      ...
    }

The input may be either ``{"entries": [...]}`` or a bare ``[...]`` list.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_MIN_CHARS = 3


def _entries(data: Any) -> list[dict[str, Any]]:
    """Normalize either ``{"entries": [...]}`` or a bare list to a list."""
    if isinstance(data, dict):
        entries = data.get("entries", [])
    else:
        entries = data
    return [e for e in entries if isinstance(e, dict)]


def lexicon_from_vocab_list(
    data: Any,
    *,
    use_headword: bool = False,
    min_chars: int = _MIN_CHARS,
) -> dict[str, str]:
    """Build a ``form -> lemma`` lexicon from a latincy-vocab list.

    Each entry's ``forms_seen`` (the inflected surfaces the passage actually
    used) are mapped to the entry's lemma — so drills built from this stay
    passage-rooted, exactly like the in-house ``passage_lexicon`` but sourced
    from latincy-vocab's better lemmatization/citation data.

    Args:
        data: Parsed latincy-vocab JSON (dict with ``entries`` or a list).
        use_headword: Map to the citation ``headword`` (e.g. ``"amicus, amici,
            m."``) instead of the bare ``lemma``. Off by default — bare lemmas
            are what the form->lemma matching drills expect.
        min_chars: Skip forms/targets shorter than this.

    Returns:
        ``{form: target}`` with morphologically interesting pairs (form != target)
        and alphabetic, sufficiently long forms only.
    """
    lexicon: dict[str, str] = {}
    for entry in _entries(data):
        target = (
            entry.get("headword")
            if use_headword
            else (entry.get("display_lemma") or entry.get("lemma"))
        )
        if not target:
            continue
        for form in entry.get("forms_seen", []):
            if not isinstance(form, str) or not form.isalpha():
                continue
            if len(form) < min_chars:
                continue
            if form.lower() == target.lower():
                continue
            lexicon.setdefault(form, target)
    return lexicon


def glosses_from_vocab_list(data: Any) -> dict[str, list[str]]:
    """Build a ``lemma -> glosses`` map from a latincy-vocab list.

    Useful as the ``vocab_data`` gloss source for translation-style drills.
    """
    glosses: dict[str, list[str]] = {}
    for entry in _entries(data):
        lemma = entry.get("display_lemma") or entry.get("lemma")
        entry_glosses = entry.get("glosses") or []
        if lemma and entry_glosses:
            glosses.setdefault(lemma, list(entry_glosses))
    return glosses


def load_vocab_list(path: str | Path) -> Any:
    """Read a latincy-vocab JSON export from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
