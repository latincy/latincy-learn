"""Tests for primer discovery and sentence loading."""
from __future__ import annotations

import json

import pytest

from latincy_learn.data.primers import (
    PRIMER_LEVELS,
    discover_primers,
    load_primer_sentences,
)


SAMPLE_RECORDS = [
    {"text": "Quōdam in oppīdō Ītaliae ōlim nātus est puer.", "work": "A First Latin Reader", "author": "Nutting", "chapter": 1, "position": 0},
    {"text": "Puer erat parvus et pulcher.", "work": "A First Latin Reader", "author": "Nutting", "chapter": 1, "position": 1},
    {"text": "Māter puerī erat bona fēmina.", "work": "A First Latin Reader", "author": "Nutting", "chapter": 2, "position": 0},
    {"text": "In silvā magnā lupus habitābat quī omnēs agricolās terruit.", "work": "A First Latin Reader", "author": "Nutting", "chapter": 3, "position": 0},
    {"text": "Ad Alpēs iter longum erat et difficile per viās angustās.", "work": "Ad Alpēs", "author": "Nutting", "chapter": 1, "position": 0},
    {"text": "Montēs altī nive opertī erant.", "work": "Ad Alpēs", "author": "Nutting", "chapter": 2, "position": 0},
    {"text": "Duo.", "work": "A First Latin Reader", "author": "Nutting", "chapter": 1, "position": 2},
]


@pytest.fixture
def mock_primers_dir(tmp_path):
    """Create a mock primers directory with JSONL files."""
    primers_dir = tmp_path / "sentences"
    primers_dir.mkdir()
    jsonl_path = primers_dir / "primers.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in SAMPLE_RECORDS]
    jsonl_path.write_text("\n".join(lines), encoding="utf-8")
    return primers_dir


@pytest.fixture
def mock_text_dir(tmp_path):
    """Create a mock primers directory with only plain text files."""
    text_dir = tmp_path / "sentences"
    text_dir.mkdir()
    txt_path = text_dir / "primers_sentences.txt"
    txt_path.write_text(
        "Gallia est omnis divisa in partes tres.\n"
        "Arma virumque cano Troiae qui primus ab oris.\n"
        "Veni vidi vici.\n",
        encoding="utf-8",
    )
    return text_dir


class TestDiscoverPrimers:
    def test_finds_jsonl_files(self, mock_primers_dir):
        found = discover_primers(mock_primers_dir)
        assert len(found) == 1
        assert found[0].suffix == ".jsonl"

    def test_empty_dir_returns_empty(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert discover_primers(empty) == []

    def test_nonexistent_dir_returns_empty(self, tmp_path):
        assert discover_primers(tmp_path / "nope") == []


class TestLoadPrimerSentences:
    def test_loads_all_sentences(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir, min_tokens=1, max_tokens=100
        )
        # "Duo." is 1 token, should be included with min_tokens=1
        assert len(sentences) == len(SAMPLE_RECORDS)

    def test_filters_by_token_count(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir, min_tokens=4, max_tokens=25
        )
        for s in sentences:
            token_count = len(s.text.split())
            assert 4 <= token_count <= 25
        # "Duo." (1 token) should be filtered out
        texts = [s.text for s in sentences]
        assert "Duo." not in texts

    def test_filters_by_work(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir,
            works=["Ad Alpēs"],
            min_tokens=1, max_tokens=100,
        )
        assert all(s.metadata["work"] == "Ad Alpēs" for s in sentences)
        assert len(sentences) == 2

    def test_filters_by_level(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir,
            level="intermediate",
            min_tokens=1, max_tokens=100,
        )
        # Only "Ad Alpēs" is intermediate
        assert all(s.metadata["work"] == "Ad Alpēs" for s in sentences)

    def test_filters_by_max_chapter(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir,
            max_chapter=1,
            min_tokens=1, max_tokens=100,
        )
        for s in sentences:
            if s.metadata["chapter"] is not None:
                assert s.metadata["chapter"] <= 1

    def test_sentence_metadata_populated(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir, min_tokens=1, max_tokens=100
        )
        first = sentences[0]
        assert first.source.startswith("primer:")
        assert "work" in first.metadata
        assert "author" in first.metadata
        assert "chapter" in first.metadata
        assert "position" in first.metadata

    def test_file_not_found_on_empty_dir(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError):
            load_primer_sentences(primers_dir=empty)

    def test_plain_text_fallback(self, mock_text_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_text_dir, min_tokens=1, max_tokens=100
        )
        assert len(sentences) == 3
        texts = [s.text for s in sentences]
        assert "Gallia est omnis divisa in partes tres." in texts

    def test_level_beginner_filters_correctly(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir,
            level="beginner",
            min_tokens=1, max_tokens=100,
        )
        # Only "A First Latin Reader" is beginner
        assert all(s.metadata["work"] == "A First Latin Reader" for s in sentences)

    def test_combined_filters(self, mock_primers_dir):
        sentences = load_primer_sentences(
            primers_dir=mock_primers_dir,
            works=["A First Latin Reader"],
            max_chapter=1,
            min_tokens=3, max_tokens=10,
        )
        for s in sentences:
            assert s.metadata["work"] == "A First Latin Reader"
            assert s.metadata["chapter"] <= 1
            assert 3 <= len(s.text.split()) <= 10


class TestPrimerLevels:
    def test_has_beginner_entries(self):
        beginner = [w for w, lv in PRIMER_LEVELS.items() if lv == "beginner"]
        assert len(beginner) > 0

    def test_has_intermediate_entries(self):
        intermediate = [w for w, lv in PRIMER_LEVELS.items() if lv == "intermediate"]
        assert len(intermediate) > 0

    def test_all_values_are_valid(self):
        for work, level in PRIMER_LEVELS.items():
            assert level in ("beginner", "intermediate"), f"{work}: {level}"
