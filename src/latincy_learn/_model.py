"""Producer-side spaCy import gate.

The core library (exercises, bank serialization, the substrate adapter) is
stdlib-only; spaCy and the LatinCy model ship in the optional ``[model]``
extra. Every producer entry point that needs a live model imports spaCy
through :func:`require_spacy` so the failure mode is a clear install hint,
not a bare ImportError.
"""
from __future__ import annotations

from typing import Any

MODEL_WHEEL = (
    "https://huggingface.co/latincy/la_core_web_lg/resolve/main/"
    "la_core_web_lg-3.9.8-py3-none-any.whl"
)

HINT = (
    "spaCy is not installed. Producer-side generation needs the model extra:\n"
    "  pip install 'latincy-learn[model]'   (or: uv sync --extra model)\n"
    f"  pip install {MODEL_WHEEL}"
)

#: For a model that spaCy cannot find (LatinCy models are not ``spacy download`` models).
MODEL_HINT = f"The default model is installed from its wheel:\n  pip install {MODEL_WHEEL}"


def require_spacy() -> Any:
    """Import and return the ``spacy`` module, or exit-worthy SystemExit."""
    try:
        import spacy
    except ImportError as exc:
        raise SystemExit(HINT) from exc
    return spacy
