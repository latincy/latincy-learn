"""Optional entity knowledge base: short descriptions for who-is-who drills.

Reads a JSON-lines file of entries in latincy-kb's ``KBEntry`` shape —
``{"label", "aliases", "entity_type", "description", ...}`` — and serves
descriptions by name. The format is plain JSONL, so this module imports no
latincy-kb code (house precedent: ``txtd.py`` / ``vocab_list.py`` read external
formats without importing their producers). Everything here is optional: no
file, no descriptions, and the drills are generated from the entity layer
alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_kb(path: str | Path) -> dict[str, dict[str, Any]]:
    """``name (lower-cased) -> entry`` for every label and alias in the file.

    First entry wins on a name collision. Blank lines are skipped; a malformed
    line raises, since a KB file is explicit user input.
    """
    kb: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        names = [entry.get("label", "")] + list(entry.get("aliases") or [])
        for name in names:
            key = str(name).strip().lower()
            if key:
                kb.setdefault(key, entry)
    return kb


def describe(kb: dict[str, dict[str, Any]] | None, *names: str) -> str:
    """The first non-empty description found under any of ``names``, else ``""``."""
    if not kb:
        return ""
    for name in names:
        entry = kb.get(str(name or "").strip().lower())
        if entry and str(entry.get("description") or "").strip():
            return str(entry["description"]).strip()
    return ""
