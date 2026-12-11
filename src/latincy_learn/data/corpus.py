"""Corpus loaders for raw text, sentence files, and CoNLL-U treebanks."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAMPLE_SENTENCES: list[str] = [
    "Gallia est omnis divisa in partes tres.",
    "Arma virumque cano, Troiae qui primus ab oris.",
    "Veni, vidi, vici.",
    "Carthago delenda est.",
    "Alea iacta est.",
    "Cogito, ergo sum.",
    "Et tu, Brute?",
    "Carpe diem.",
    "In vino veritas.",
    "Amor vincit omnia.",
    "Roma non fuit una die aedificata.",
    "Pater noster, qui es in caelis.",
    "Aquila non capit muscas.",
    "Errare humanum est.",
    "Dulce et decorum est pro patria mori.",
]


@dataclass
class Sentence:
    """A sentence with optional metadata."""

    text: str
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def load_sentences(texts: list[str], source: str = "") -> list[Sentence]:
    """Wrap raw strings into Sentence objects."""
    return [Sentence(text=t, source=source) for t in texts]


def load_sample_sentences() -> list[Sentence]:
    """Load built-in sample sentences."""
    return load_sentences(SAMPLE_SENTENCES, source="built-in")


def load_text_file(path: str | Path) -> list[Sentence]:
    """Load sentences from a plain text file (one per line)."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    return load_sentences(
        [line.strip() for line in lines if line.strip()],
        source=str(p),
    )


def load_conllu(path: str | Path) -> list[Sentence]:
    """Load sentences from a CoNLL-U file via '# text = ...' comment lines."""
    p = Path(path)
    sentences: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("# text = "):
            sentences.append(line[len("# text = "):].strip())
    return load_sentences(sentences, source=str(p))
