"""Tests for the latincy-vocab output adapter (data contract, no import)."""
from latincy_learn.data.vocab_list import (
    lexicon_from_vocab_list,
    glosses_from_vocab_list,
)

# A latincy-vocab export fragment (VocabEntry.to_dict() shape).
SAMPLE = {
    "entries": [
        {
            "lemma": "amicus",
            "display_lemma": "amicus",
            "headword": "amicus, amici, m.",
            "glosses": ["friend", "ally"],
            "forms_seen": ["amicus", "amicum", "amici"],
        },
        {
            "lemma": "video",
            "display_lemma": "video",
            "headword": "video, videre, vidi, visus",
            "glosses": ["see", "perceive"],
            "forms_seen": ["videt", "vidit", "video"],  # 'video' == lemma -> dropped
        },
    ]
}


class TestLexiconFromVocabList:
    def test_maps_forms_to_lemma(self):
        lex = lexicon_from_vocab_list(SAMPLE)
        assert lex["amicum"] == "amicus"
        assert lex["videt"] == "video"

    def test_drops_form_equal_to_lemma(self):
        lex = lexicon_from_vocab_list(SAMPLE)
        assert "video" not in lex  # form == lemma is uninteresting

    def test_use_headword_maps_to_citation(self):
        lex = lexicon_from_vocab_list(SAMPLE, use_headword=True)
        assert lex["amicum"] == "amicus, amici, m."

    def test_accepts_bare_list(self):
        lex = lexicon_from_vocab_list(SAMPLE["entries"])
        assert lex["amici"] == "amicus"


class TestGlossesFromVocabList:
    def test_lemma_to_glosses(self):
        g = glosses_from_vocab_list(SAMPLE)
        assert g["amicus"] == ["friend", "ally"]
        assert g["video"] == ["see", "perceive"]
