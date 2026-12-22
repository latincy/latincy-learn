"""Corpus loaders for raw text and sentence files (collections: ``data.readers``)."""
from __future__ import annotations

import re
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


# Missing from spaCy's Latin abbreviation list (3.8): without them the sentencizer
# ends a sentence after them ("Sp. | Postumius", "pr. | Kal.").
_ABBREVIATIONS = ("App.", "Sp.", "Tib.", "pr.")


def split_sentences(
    text: str, min_tokens: int = 4, max_tokens: int = 25, source: str = "",
) -> list[Sentence]:
    """Plaintext split into sentences by punctuation, kept by whitespace-token length.

    A blank Latin pipeline with spaCy's rule-based sentencizer (needs the ``[model]``
    extra, not the model): cheap enough to run before the model loads.
    """
    from latincy_learn._model import require_spacy

    nlp = require_spacy().blank("la")
    nlp.add_pipe("sentencizer")
    for abbreviation in _ABBREVIATIONS:
        nlp.tokenizer.add_special_case(abbreviation, [{"ORTH": abbreviation}])
    nlp.max_length = max(nlp.max_length, len(text) + 1)
    out: list[Sentence] = []
    for para in re.split(r"\n\s*\n", text):   # a blank line may hold spaces
        if not para.strip():
            continue
        for sent in nlp(" ".join(para.split())).sents:
            t = sent.text.strip()
            if min_tokens <= len(t.split()) <= max_tokens:
                out.append(Sentence(text=t, source=source))
    return out
