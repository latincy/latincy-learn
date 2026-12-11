"""UD treebank discovery and sentence loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from latincy_learn.data.corpus import Sentence, load_conllu

# Known UD Latin treebank names
TREEBANK_NAMES: dict[str, str] = {
    "perseus": "UD_Latin-Perseus",
    "proiel": "UD_Latin-PROIEL",
    "ittb": "UD_Latin-ITTB",
    "llct": "UD_Latin-LLCT",
    "udante": "UD_Latin-UDante",
}

# Default path resolves to sibling latincy-texts treebank assets
_DEFAULT_UD_DIR = (
    Path(__file__).resolve().parents[4]
    / "latincy-texts"
    / "assets"
    / "treebanks"
    / "raw"
    / "ud"
)


def discover_treebanks(ud_dir: str | Path | None = None) -> dict[str, list[Path]]:
    """Find available CoNLL-U files under the UD treebank directory.

    Returns a dict mapping short name (e.g. "perseus") to list of .conllu files.
    """
    base = Path(ud_dir) if ud_dir else _DEFAULT_UD_DIR
    found: dict[str, list[Path]] = {}
    for short_name, dir_name in TREEBANK_NAMES.items():
        tb_dir = base / dir_name
        if tb_dir.is_dir():
            conllu_files = sorted(tb_dir.glob("*.conllu"))
            if conllu_files:
                found[short_name] = conllu_files
    return found


def load_treebank_sentences(
    treebank: str = "perseus",
    ud_dir: str | Path | None = None,
    min_tokens: int = 4,
    max_tokens: int = 25,
) -> list[Sentence]:
    """Load and filter sentences from a UD treebank.

    Args:
        treebank: Short name (perseus, proiel, ittb, llct, udante).
        ud_dir: Override path to UD treebank root.
        min_tokens: Minimum whitespace-tokenized length.
        max_tokens: Maximum whitespace-tokenized length.

    Returns:
        List of Sentence objects filtered by token count.

    Raises:
        FileNotFoundError: If treebank directory or files not found.
        ValueError: If treebank name is not recognized.
    """
    if treebank not in TREEBANK_NAMES:
        raise ValueError(
            f"Unknown treebank '{treebank}'. "
            f"Available: {', '.join(TREEBANK_NAMES)}"
        )

    available = discover_treebanks(ud_dir)
    if treebank not in available:
        base = Path(ud_dir) if ud_dir else _DEFAULT_UD_DIR
        raise FileNotFoundError(
            f"Treebank '{treebank}' not found at {base / TREEBANK_NAMES[treebank]}"
        )

    sentences: list[Sentence] = []
    for conllu_path in available[treebank]:
        sentences.extend(load_conllu(conllu_path))

    # Filter by token count (simple whitespace split)
    filtered = [
        s for s in sentences
        if min_tokens <= len(s.text.split()) <= max_tokens
    ]
    return filtered
