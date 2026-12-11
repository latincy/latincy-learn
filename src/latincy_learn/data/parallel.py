"""Parallel Latin-English corpus loader."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from latincy_learn.data.corpus import Sentence

# Default path resolves to project-root data/parallel/ (not sibling repo)
_DEFAULT_PARALLEL_DIR = Path(__file__).resolve().parents[3] / "data" / "parallel"


def load_parallel_sentences(
    parallel_dir: str | Path | None = None,
    sources: list[str] | None = None,
    min_tokens: int = 4,
    max_tokens: int = 25,
) -> list[Sentence]:
    """Load sentence pairs from parallel corpus JSONL files.

    Each JSONL line is expected to have: {"la": "...", "en": "...", "source": "..."}

    The returned Sentence objects use the Latin text as ``text`` and store the
    English translation in ``metadata["en"]``.

    Args:
        parallel_dir: Override path to parallel corpus directory.
        sources: Only include pairs from these source files/labels.
        min_tokens: Minimum whitespace-tokenized length (Latin side).
        max_tokens: Maximum whitespace-tokenized length (Latin side).

    Returns:
        List of Sentence objects with metadata containing ``en`` and ``source_file``.

    Raises:
        FileNotFoundError: If no JSONL files found in the directory.
    """
    base = Path(parallel_dir) if parallel_dir else _DEFAULT_PARALLEL_DIR

    if not base.is_dir():
        raise FileNotFoundError(f"Parallel corpus directory not found: {base}")

    jsonl_files = sorted(base.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No JSONL files found in {base}")

    sentences: list[Sentence] = []
    for jsonl_path in jsonl_files:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record: dict[str, Any] = json.loads(line)
            la = record.get("la", "").strip()
            en = record.get("en", "").strip()
            source_file = record.get("source", "")

            if not la or not en:
                continue

            # Filter by source label
            if sources is not None and source_file not in sources:
                continue

            # Filter by token count (Latin side)
            token_count = len(la.split())
            if not (min_tokens <= token_count <= max_tokens):
                continue

            sentences.append(Sentence(
                text=la,
                source=f"parallel:{source_file}" if source_file else "parallel",
                metadata={
                    "en": en,
                    "source_file": source_file,
                },
            ))

    return sentences
