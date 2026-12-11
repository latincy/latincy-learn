"""Wikisource pedagogical primer discovery and sentence loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from latincy_learn.data.corpus import Sentence, load_text_file

# Difficulty classification for known primer works
PRIMER_LEVELS: dict[str, str] = {
    "A First Latin Reader": "beginner",
    "Ad Alpes": "intermediate",
    "Ad Alpēs": "intermediate",
    "Carolus et Maria": "beginner",
    "Easy Latin Stories": "beginner",
    "Easy Latin Plays": "beginner",
    "Ora Maritima": "intermediate",
    "Colloquia familiaria": "intermediate",
    "Fabulae Faciles": "beginner",
    "Ritchie's Fabulae Faciles": "beginner",
    "Latin for Beginners": "beginner",
    "A Latin Reader for the Lower Forms": "beginner",
    "Collar and Daniell's First Year Latin": "beginner",
    "Via Latina": "beginner",
}

# Default path resolves to sibling latincy-texts primer assets
_DEFAULT_PRIMERS_DIR = (
    Path(__file__).resolve().parents[4]
    / "latincy-texts"
    / "collections"
    / "primers"
    / "sentences"
)


def discover_primers(primers_dir: str | Path | None = None) -> list[Path]:
    """Find available JSONL primer files under the primers directory.

    Returns a list of .jsonl file paths, sorted by name.
    """
    base = Path(primers_dir) if primers_dir else _DEFAULT_PRIMERS_DIR
    if not base.is_dir():
        return []
    return sorted(base.glob("*.jsonl"))


def load_primer_sentences(
    primers_dir: str | Path | None = None,
    works: list[str] | None = None,
    level: str | None = None,
    max_chapter: int | None = None,
    min_tokens: int = 4,
    max_tokens: int = 25,
) -> list[Sentence]:
    """Load and filter sentences from primer JSONL files.

    Args:
        primers_dir: Override path to primers sentence directory.
        works: Restrict to specific work titles.
        level: Filter by difficulty ("beginner" or "intermediate") via PRIMER_LEVELS.
        max_chapter: Only include sentences from first N chapters per work.
        min_tokens: Minimum whitespace-tokenized length.
        max_tokens: Maximum whitespace-tokenized length.

    Returns:
        List of Sentence objects filtered by the given criteria.

    Raises:
        FileNotFoundError: If no JSONL files found and no text fallback available.
    """
    base = Path(primers_dir) if primers_dir else _DEFAULT_PRIMERS_DIR
    jsonl_files = discover_primers(base)

    if not jsonl_files:
        # Fallback: try plain text files
        txt_files = sorted(base.glob("*.txt")) if base.is_dir() else []
        if txt_files:
            sentences: list[Sentence] = []
            for txt_path in txt_files:
                sentences.extend(load_text_file(txt_path))
            return [
                s for s in sentences
                if min_tokens <= len(s.text.split()) <= max_tokens
            ]
        raise FileNotFoundError(
            f"No primer files found at {base}"
        )

    # Build set of works matching the requested level
    level_works: set[str] | None = None
    if level:
        level_works = {w for w, lv in PRIMER_LEVELS.items() if lv == level}

    sentences: list[Sentence] = []
    for jsonl_path in jsonl_files:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record: dict[str, Any] = json.loads(line)
            text = record.get("text", "")
            work = record.get("work", "")
            author = record.get("author", "unknown")
            chapter = record.get("chapter")

            # Filter by specific works
            if works and work not in works:
                continue

            # Filter by difficulty level
            if level_works is not None and work not in level_works:
                continue

            # Filter by max chapter
            if max_chapter is not None and chapter is not None and chapter > max_chapter:
                continue

            # Filter by token count
            token_count = len(text.split())
            if not (min_tokens <= token_count <= max_tokens):
                continue

            sentences.append(Sentence(
                text=text,
                source=f"primer:{work}",
                metadata={
                    "work": work,
                    "author": author,
                    "chapter": chapter,
                    "position": record.get("position", 0),
                },
            ))

    return sentences
