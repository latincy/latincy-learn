"""Comparison keys for typed Latin answers.

Learners (and editions) differ on macrons, i/j and u/v; none of those
should make a right answer wrong. ``fold`` maps a string to a key that
ignores them, plus case and surrounding whitespace.
"""
from __future__ import annotations

import unicodedata


def fold(text: str) -> str:
    """``"Ambulāvit "`` / ``"ambulauit"`` -> ``"ambulauit"``."""
    decomposed = unicodedata.normalize("NFD", str(text or ""))
    bare = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(bare.lower().replace("j", "i").replace("v", "u").split())
