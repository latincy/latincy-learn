"""Lazy-loading wrapper for word-list data files (lookups, counts, collocations, glosses)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from latincy_learn.text import fold


# No default directory: the files are read only from a directory the caller names (--words-dir).
# None ship with the package.


class VocabularyData:
    """Access word-list lookup lemmas, homonyms, and frequency data.

    All I/O is deferred until first access — no startup penalty.
    """

    def __init__(self, words_dir: str | Path | None = None) -> None:
        self._words_dir = Path(words_dir) if words_dir else None
        self._lookup_lemmas: dict[str, str] | None = None
        self._homonyms: dict[str, list[str]] | None = None
        self._frequency: dict[str, dict[str, int]] | None = None
        self._collocations: dict[str, list[tuple[str, float]]] | None = None
        self._glosses: dict[str, dict[str, Any]] | None = None
        self._gloss_records: dict[str, list[dict[str, Any]]] = {}
        self._gloss_keys: dict[str, list[str]] = {}

    def _file(self, name: str) -> Path | None:
        """Path of one word-list file, or None when no directory was given."""
        return self._words_dir / name if self._words_dir is not None else None

    @property
    def has_lookups(self) -> bool:
        """Whether the form -> lemma file is there (the vocab and match quiz modes need it)."""
        path = self._file("latin-lookup-lemmas.json")
        return path is not None and path.exists()

    @property
    def lookup_lemmas(self) -> dict[str, str]:
        """Form -> lemma mapping (948K+ entries); empty when the file is absent."""
        if self._lookup_lemmas is None:
            path = self._file("latin-lookup-lemmas.json")
            self._lookup_lemmas = json.loads(path.read_text(encoding="utf-8")) if path is not None and path.exists() else {}
        return self._lookup_lemmas

    @property
    def homonyms(self) -> dict[str, list[str]]:
        """Ambiguous forms -> list of possible lemmas."""
        if self._homonyms is None:
            path = self._file("latin-homonyms.json")
            self._homonyms = json.loads(path.read_text(encoding="utf-8")) if path is not None and path.exists() else {}
        return self._homonyms

    @property
    def frequency(self) -> dict[str, dict[str, int]]:
        """Word -> {rank, count} from frequency rankings."""
        if self._frequency is None:
            self._frequency = {}
            path = self._file("latin-wordcounts.tsv")
            lines = path.read_text(encoding="utf-8").splitlines()[1:] if path is not None and path.exists() else []
            for line in lines:
                parts = line.split("\t")
                if len(parts) >= 3:
                    rank_str, word, count_str = parts[0], parts[1], parts[2]
                    try:
                        self._frequency[word] = {
                            "rank": int(rank_str),
                            "count": int(count_str),
                        }
                    except ValueError:
                        continue
        return self._frequency

    @property
    def collocations(self) -> dict[str, list[tuple[str, float]]]:
        """Word -> list of (collocate, PPMI score) sorted by score descending."""
        if self._collocations is None:
            self._collocations = {}
            path = self._file("latin-collocations.tsv")
            if path is not None and path.exists():
                for line in path.read_text(encoding="utf-8").splitlines()[1:]:
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        word1, word2 = parts[0], parts[1]
                        try:
                            ppmi = float(parts[2])
                        except ValueError:
                            continue
                        if word1 not in self._collocations:
                            self._collocations[word1] = []
                        self._collocations[word1].append((word2, ppmi))
                        if word2 not in self._collocations:
                            self._collocations[word2] = []
                        self._collocations[word2].append((word1, ppmi))
                # Sort by PPMI descending
                for word in self._collocations:
                    self._collocations[word].sort(key=lambda x: -x[1])
        return self._collocations

    @property
    def glosses(self) -> dict[str, dict[str, Any]]:
        """Lemma -> {pos, glosses} from ``latin-glosses.jsonl``; empty when the file is absent."""
        if self._glosses is None:
            self._glosses = {}
            path = self._file("latin-glosses.jsonl")
            if path is not None and path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    lemma = record.get("lemma", "")
                    if not lemma:
                        continue
                    entry = {
                        "pos": record.get("pos", ""),
                        "glosses": record.get("glosses", []),
                    }
                    key = lemma.lower()
                    if key not in self._glosses:
                        self._glosses[key] = entry
                        self._gloss_keys.setdefault(fold(key), []).append(key)
                    # Homographs (noun and verb *furor*) keep a record each.
                    self._gloss_records.setdefault(key, []).append(entry)
        return self._glosses

    def get_glosses(self, lemma: str, pos: str | None = None) -> list[str]:
        """Return English glosses for a Latin lemma, or empty list if not found.

        The file spells with ``v`` and ``j``; a lemma in another spelling
        (*inuidia*) is found all the same. With ``pos`` (the file's own
        names: ``noun``, ``verb``, ``adj``, ``adv``, ``name``, ...) only the
        record of that part of speech answers, so noun *furor* does not get
        the verb's glosses; without it, the lemma's first record.
        """
        glosses = self.glosses
        key = lemma.lower()
        keys = [key] if key in glosses else self._gloss_keys.get(fold(key), [])
        for k in keys:
            if pos is None:
                return glosses[k]["glosses"]
            for record in self._gloss_records.get(k, []):
                if record["pos"] == pos:
                    return record["glosses"]
        return []

    def get_collocates(self, word: str, n: int = 10) -> list[tuple[str, float]]:
        """Return top-N collocates for a word by PPMI score."""
        return self.collocations.get(word, [])[:n]

    def get_rank(self, word: str) -> int | None:
        """Return frequency rank for a word, or None if not found."""
        entry = self.frequency.get(word)
        if entry is None:
            # Try lowercase
            entry = self.frequency.get(word.lower())
        return entry["rank"] if entry else None

    def is_common(self, word: str, threshold: int = 5000) -> bool:
        """Return True if word is within the top *threshold* by frequency."""
        rank = self.get_rank(word)
        return rank is not None and rank <= threshold
