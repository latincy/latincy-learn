"""Tests for VocabularyData — lazy loading, get_rank, is_common."""
from __future__ import annotations

import json

import pytest

from latincy_learn.data.vocabulary import VocabularyData


@pytest.fixture
def vocab_dir(tmp_path):
    """Create fixture vocabulary data files in a temp directory."""
    # lookup lemmas
    lemmas = {
        "aquam": "aqua",
        "aquae": "aqua",
        "aqua": "aqua",
        "terram": "terra",
        "terra": "terra",
        "ignis": "ignis",
        "ignem": "ignis",
    }
    (tmp_path / "latin-lookup-lemmas.json").write_text(
        json.dumps(lemmas), encoding="utf-8"
    )

    # homonyms
    homonyms = {
        "acies": ["acies", "acies"],
        "forma": ["forma", "formo"],
    }
    (tmp_path / "latin-homonyms.json").write_text(
        json.dumps(homonyms), encoding="utf-8"
    )

    # wordcounts
    wordcounts = "rank\tword\tcount\n"
    wordcounts += "1\tet\t9015677\n"
    wordcounts += "2\tin\t6067919\n"
    wordcounts += "100\taqua\t50000\n"
    wordcounts += "5000\tterra\t1000\n"
    wordcounts += "25000\tignis\t50\n"
    (tmp_path / "latin-wordcounts.tsv").write_text(wordcounts, encoding="utf-8")

    # collocations
    collocations = "word1\tword2\tppmi\tco_count\tfreq1\tfreq2\n"
    collocations += "aqua\tterra\t5.5\t100\t50000\t1000\n"
    collocations += "aqua\tignis\t3.2\t50\t50000\t50\n"
    collocations += "rex\turbs\t7.1\t200\t30000\t20000\n"
    (tmp_path / "latin-collocations.tsv").write_text(collocations, encoding="utf-8")

    # glosses
    glosses_lines = [
        json.dumps({"lemma": "aqua", "pos": "noun", "glosses": ["water"]}),
        json.dumps({"lemma": "rex", "pos": "noun", "glosses": ["king", "ruler"]}),
        json.dumps({"lemma": "ago", "pos": "verb", "glosses": ["drive", "do", "act"]}),
    ]
    (tmp_path / "latin-glosses.jsonl").write_text(
        "\n".join(glosses_lines), encoding="utf-8"
    )

    return tmp_path


class TestVocabularyData:
    def test_lazy_loading_no_io_on_init(self, vocab_dir):
        """No files read until properties accessed."""
        vd = VocabularyData(words_dir=vocab_dir)
        # Internal caches should be None
        assert vd._lookup_lemmas is None
        assert vd._homonyms is None
        assert vd._frequency is None

    def test_lookup_lemmas(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.lookup_lemmas["aquam"] == "aqua"
        assert vd.lookup_lemmas["terram"] == "terra"
        assert len(vd.lookup_lemmas) == 7

    def test_homonyms(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert "acies" in vd.homonyms
        assert "forma" in vd.homonyms
        assert vd.homonyms["forma"] == ["forma", "formo"]

    def test_frequency(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.frequency["et"]["rank"] == 1
        assert vd.frequency["et"]["count"] == 9015677
        assert vd.frequency["aqua"]["rank"] == 100

    def test_get_rank(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.get_rank("aqua") == 100
        assert vd.get_rank("terra") == 5000
        assert vd.get_rank("nonexistent") is None

    def test_get_rank_case_insensitive(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.get_rank("Aqua") == 100

    def test_is_common(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.is_common("aqua") is True           # rank 100
        assert vd.is_common("terra") is True           # rank 5000
        assert vd.is_common("ignis") is False          # rank 25000
        assert vd.is_common("ignis", threshold=30000) is True

    def test_collocations(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        collocs = vd.collocations
        # aqua has two collocates: terra and ignis
        assert "aqua" in collocs
        assert len(collocs["aqua"]) == 2
        # Sorted by PPMI descending
        assert collocs["aqua"][0][0] == "terra"
        assert collocs["aqua"][0][1] == 5.5

    def test_get_collocates(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        top = vd.get_collocates("aqua", n=1)
        assert len(top) == 1
        assert top[0][0] == "terra"

    def test_get_collocates_missing(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.get_collocates("nonexistent") == []

    def test_collocations_bidirectional(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        # terra should have aqua as a collocate (bidirectional)
        assert "terra" in vd.collocations
        terra_words = [w for w, _ in vd.collocations["terra"]]
        assert "aqua" in terra_words

    def test_glosses(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert "aqua" in vd.glosses
        assert vd.glosses["aqua"]["glosses"] == ["water"]
        assert vd.glosses["aqua"]["pos"] == "noun"

    def test_get_glosses(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.get_glosses("rex") == ["king", "ruler"]
        assert vd.get_glosses("ago") == ["drive", "do", "act"]

    def test_get_glosses_case_insensitive(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.get_glosses("Rex") == ["king", "ruler"]

    def test_get_glosses_missing(self, vocab_dir):
        vd = VocabularyData(words_dir=vocab_dir)
        assert vd.get_glosses("nonexistent") == []

    def test_caching(self, vocab_dir):
        """Second access uses cached data, not re-reading files."""
        vd = VocabularyData(words_dir=vocab_dir)
        _ = vd.lookup_lemmas
        first = vd._lookup_lemmas
        _ = vd.lookup_lemmas
        assert vd._lookup_lemmas is first  # Same object


def test_absent_words_dir_reads_as_empty(tmp_path):
    """No latincy-words outputs (a PyPI install): empty data, not a traceback."""
    from latincy_learn.data.vocabulary import VocabularyData

    vocab = VocabularyData(words_dir=tmp_path / "nowhere")
    assert not vocab.has_lookups
    assert vocab.lookup_lemmas == {} and vocab.homonyms == {} and vocab.frequency == {}
    assert vocab.get_rank("amor") is None and not vocab.is_common("amor")
    assert vocab.get_glosses("amor") == [] and vocab.get_collocates("amor") == []
