"""Tests for parallel corpus loader."""
from __future__ import annotations

import json

import pytest

from latincy_learn.data.parallel import load_parallel_sentences


@pytest.fixture
def parallel_dir(tmp_path):
    """Create a temporary parallel corpus directory with sample JSONL."""
    corpus_dir = tmp_path / "parallel"
    corpus_dir.mkdir()
    jsonl_path = corpus_dir / "corpus.jsonl"
    records = [
        {"la": "Rex aquam bibit.", "en": "The king drinks water.", "source": "loeb"},
        {"la": "Miles gladio pugnat.", "en": "The soldier fights with a sword.", "source": "loeb"},
        {"la": "In principio creavit Deus caelum et terram.", "en": "In the beginning God created the heavens and the earth.", "source": "vulgate"},
        {"la": "Veni.", "en": "I came.", "source": "loeb"},  # too short (1 token)
        {"la": "Poeta carmina canit.", "en": "The poet sings songs.", "source": "vulgate"},
    ]
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    jsonl_path.write_text("\n".join(lines), encoding="utf-8")
    return corpus_dir


class TestLoadParallelSentences:
    def test_load_all(self, parallel_dir):
        sentences = load_parallel_sentences(parallel_dir=parallel_dir, min_tokens=1)
        assert len(sentences) == 5

    def test_default_token_filter(self, parallel_dir):
        sentences = load_parallel_sentences(parallel_dir=parallel_dir)
        # "Veni." (1 token) and "Rex aquam bibit." (3 tokens) etc. below min_tokens=4
        texts = [s.text for s in sentences]
        assert "Veni." not in texts
        # Only the 7-token Vulgate sentence passes the default min_tokens=4
        assert all(len(s.text.split()) >= 4 for s in sentences)

    def test_filter_by_source(self, parallel_dir):
        sentences = load_parallel_sentences(
            parallel_dir=parallel_dir, sources=["vulgate"], min_tokens=1
        )
        assert all(s.metadata["source_file"] == "vulgate" for s in sentences)
        assert len(sentences) == 2

    def test_metadata_contains_en(self, parallel_dir):
        sentences = load_parallel_sentences(parallel_dir=parallel_dir, min_tokens=1)
        for s in sentences:
            assert "en" in s.metadata
            assert len(s.metadata["en"]) > 0

    def test_metadata_contains_source_file(self, parallel_dir):
        sentences = load_parallel_sentences(parallel_dir=parallel_dir, min_tokens=1)
        for s in sentences:
            assert "source_file" in s.metadata

    def test_source_prefix(self, parallel_dir):
        sentences = load_parallel_sentences(parallel_dir=parallel_dir, min_tokens=1)
        for s in sentences:
            assert s.source.startswith("parallel:")

    def test_file_not_found_no_dir(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_parallel_sentences(parallel_dir=tmp_path / "nonexistent")

    def test_file_not_found_empty_dir(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="No JSONL"):
            load_parallel_sentences(parallel_dir=empty)

    def test_max_tokens_filter(self, parallel_dir):
        sentences = load_parallel_sentences(
            parallel_dir=parallel_dir, min_tokens=1, max_tokens=3
        )
        # All 3-or-fewer token sentences pass
        assert all(len(s.text.split()) <= 3 for s in sentences)
        # The 7-token Vulgate sentence should be excluded
        texts = [s.text for s in sentences]
        assert "In principio creavit Deus caelum et terram." not in texts

    def test_skips_blank_lines(self, tmp_path):
        corpus_dir = tmp_path / "parallel"
        corpus_dir.mkdir()
        content = (
            json.dumps({"la": "Rex aquam bibit.", "en": "The king drinks water.", "source": "x"})
            + "\n\n"
            + json.dumps({"la": "Poeta carmina canit.", "en": "The poet sings.", "source": "x"})
            + "\n"
        )
        (corpus_dir / "test.jsonl").write_text(content, encoding="utf-8")
        sentences = load_parallel_sentences(parallel_dir=corpus_dir, min_tokens=1)
        assert len(sentences) == 2
