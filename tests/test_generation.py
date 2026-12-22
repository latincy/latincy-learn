"""Tests for NLP-driven question generation — mock-first, no LatinCy needed."""
from __future__ import annotations

import json

import pytest

from tests.conftest import make_mock_doc, make_mock_nlp, make_mock_token
from latincy_learn.data.vocabulary import VocabularyData
from latincy_learn.generation import (
    ALL_TYPES,
    select_cloze_target,
    make_cloze_exercise,
    make_free_response_exercise,
    make_match_madness_exercise,
    make_vocab_exercise,
    passage_lexicon,
    generate_exercises,
)


# -- Fixtures ------------------------------------------------------------------


@pytest.fixture
def vocab_dir(tmp_path):
    """Minimal vocabulary data for generation tests."""
    lemmas = {
        "aquam": "aqua",
        "aquae": "aqua",
        "terram": "terra",
        "bellum": "bellum",
        "regem": "rex",
        "regis": "rex",
    }
    (tmp_path / "latin-lookup-lemmas.json").write_text(
        json.dumps(lemmas), encoding="utf-8"
    )
    (tmp_path / "latin-homonyms.json").write_text(
        json.dumps({}), encoding="utf-8"
    )
    wordcounts = "rank\tword\tcount\n"
    wordcounts += "10\tet\t9000000\n"
    wordcounts += "100\tomnis\t50000\n"
    wordcounts += "200\tdivisa\t30000\n"
    wordcounts += "500\tGallia\t10000\n"
    (tmp_path / "latin-wordcounts.tsv").write_text(wordcounts, encoding="utf-8")
    return tmp_path


@pytest.fixture
def vocab_data(vocab_dir):
    return VocabularyData(words_dir=vocab_dir)


@pytest.fixture
def nlp_with_content_words():
    """Mock NLP where sentence has content words suitable for cloze."""
    tokens = [
        make_mock_token("Gallia", lemma="gallia", pos="PROPN", i=0),
        make_mock_token("est", lemma="sum", pos="AUX", i=1),
        make_mock_token("omnis", lemma="omnis", pos="ADJ", i=2,
                        morph_features={"Case": "Nom", "Number": "Sing"}),
        make_mock_token("divisa", lemma="divido", pos="VERB", i=3,
                        morph_features={"Tense": "Past", "Voice": "Pass"}),
    ]
    return make_mock_nlp({"Gallia est omnis divisa": tokens})


@pytest.fixture
def nlp_no_content_words():
    """Mock NLP where sentence has no suitable content words."""
    tokens = [
        make_mock_token("et", lemma="et", pos="CCONJ", i=0),
        make_mock_token("in", lemma="in", pos="ADP", i=1),
    ]
    return make_mock_nlp({"et in": tokens})


# -- select_cloze_target -------------------------------------------------------


class TestSelectClozeTarget:
    def test_selects_content_pos(self, nlp_with_content_words):
        # omnis (ADJ, i=2) and divisa (VERB, i=3) are content words
        # PROPN is not in content POS set, AUX is not
        idx = select_cloze_target(
            nlp_with_content_words, "Gallia est omnis divisa"
        )
        assert idx in (2, 3)

    def test_returns_none_no_content_words(self, nlp_no_content_words):
        idx = select_cloze_target(nlp_no_content_words, "et in")
        assert idx is None

    def test_skips_short_tokens(self):
        tokens = [
            make_mock_token("ab", lemma="ab", pos="NOUN", i=0),  # too short
            make_mock_token("rex", lemma="rex", pos="NOUN", i=1),
        ]
        nlp = make_mock_nlp({"ab rex": tokens})
        idx = select_cloze_target(nlp, "ab rex")
        assert idx == 1  # Only rex qualifies (3 chars)

    def test_frequency_filter_skips_rare(self, nlp_with_content_words, vocab_dir):
        """Words beyond rank 20K should be excluded."""
        # Add a rare word to wordcounts
        wc = "rank\tword\tcount\n100\tomnis\t50000\n25000\tdivisa\t10\n"
        (vocab_dir / "latin-wordcounts.tsv").write_text(wc, encoding="utf-8")
        vd = VocabularyData(words_dir=vocab_dir)
        idx = select_cloze_target(
            nlp_with_content_words, "Gallia est omnis divisa", vd
        )
        # divisa (rank 25000) should be excluded, only omnis (rank 100) remains
        assert idx == 2

    def test_frequency_filter_skips_trivial(self, nlp_with_content_words, vocab_dir):
        """Top-50 words should be excluded."""
        wc = "rank\tword\tcount\n10\tomnis\t9000000\n200\tdivisa\t30000\n"
        (vocab_dir / "latin-wordcounts.tsv").write_text(wc, encoding="utf-8")
        vd = VocabularyData(words_dir=vocab_dir)
        idx = select_cloze_target(
            nlp_with_content_words, "Gallia est omnis divisa", vd
        )
        # omnis (rank 10) should be excluded as too trivial, only divisa remains
        assert idx == 3


# -- make_cloze_exercise -------------------------------------------------------


class TestMakeClozeExercise:
    def test_returns_prepared_exercise(self, nlp_with_content_words):
        # The passage's other words in the blank's cell (nominative singular
        # adjectives) are the wrong options; "divisa" has no cell to match.
        pool = [
            {"text": form, "lemma": lemma, "pos": "ADJ", "feats": {"Case": "Nom", "Number": "Sing"}, "name": False}
            for form, lemma in (("magna", "magnus"), ("longa", "longus"), ("tuta", "tutus"))
        ]
        ex = make_cloze_exercise(
            nlp_with_content_words, "Gallia est omnis divisa", passage_tokens=pool,
        )
        assert ex is not None
        pres = ex.present()
        assert pres["type"] == "cloze_mc"
        assert pres["sentence"] == "Gallia est ______ divisa"
        assert set(pres["options"]) == {"omnis", "magna", "longa", "tuta"}

    def test_no_card_without_three_distractors(self, nlp_with_content_words):
        """A one-option "multiple choice" used to be made here."""
        assert make_cloze_exercise(nlp_with_content_words, "Gallia est omnis divisa") is None

    def test_returns_none_no_target(self, nlp_no_content_words):
        ex = make_cloze_exercise(nlp_no_content_words, "et in")
        assert ex is None


# -- make_free_response_exercise -----------------------------------------------


class TestMakeFreeResponseExercise:
    def test_returns_prepared_exercise(self, nlp_with_content_words):
        ex = make_free_response_exercise(
            nlp_with_content_words, "Gallia est omnis divisa"
        )
        assert ex is not None
        pres = ex.present()
        assert pres["type"] == "free_response_cloze"
        assert "______" in pres["sentence"]

    def test_returns_none_no_target(self, nlp_no_content_words):
        ex = make_free_response_exercise(nlp_no_content_words, "et in")
        assert ex is None


# -- make_vocab_exercise -------------------------------------------------------


class TestMakeVocabExercise:
    def test_returns_prepared_exercise(self, vocab_data):
        ex = make_vocab_exercise(vocab_data, num_pairs=2)
        assert ex is not None
        pres = ex.present()
        assert pres["type"] == "column_match"
        assert len(pres["l2_column"]) == 2
        assert len(pres["l1_column"]) == 2

    def test_form_lemma_pairs(self, vocab_data):
        """Selected pairs should map form→lemma from lookup data."""
        ex = make_vocab_exercise(vocab_data, num_pairs=2)
        pres = ex.present()
        # All L2 entries should be valid forms from our fixture
        for form in pres["l2_column"]:
            assert form in vocab_data.lookup_lemmas


# -- The front door: plaintext -> exercises -----------------------------------


class TestPassageLexicon:
    def test_extracts_form_lemma_from_text(self):
        """Lexicon comes from THIS text's content words (form != lemma)."""
        tokens = [
            make_mock_token("puellam", lemma="puella", pos="NOUN", i=0),
            make_mock_token("videt", lemma="video", pos="VERB", i=1),
            make_mock_token("bonus", lemma="bonus", pos="ADJ", i=2),   # form==lemma -> out
            make_mock_token("et", lemma="et", pos="CCONJ", i=3),        # non-content -> out
        ]
        text = "puellam videt bonus et"
        nlp = make_mock_nlp({text: tokens})
        lex = passage_lexicon(nlp, text)
        assert lex == {"puellam": "puella", "videt": "video"}


class TestGenerateExercises:
    def test_returns_exercises_from_plaintext(self):
        nlp = make_mock_nlp()  # multiword -> DEFAULT_TOKENS
        # morph_parse: a type one sentence can carry alone. (mc_cloze needs a
        # passage for its wrong options; see tests/test_sweep_generation.py.)
        exs = generate_exercises(
            "Gallia est omnis divisa", nlp=nlp, types=["morph_parse"]
        )
        assert exs
        assert all(type(e).__name__ == "MorphParseExercise" for e in exs)
        assert generate_exercises("Gallia est omnis divisa", nlp=nlp, types=["mc_cloze"]) == []

    def test_type_filter_restricts_output(self):
        nlp = make_mock_nlp()
        exs = generate_exercises(
            "Gallia est omnis divisa", nlp=nlp, types=["column_match"]
        )
        assert all(type(e).__name__ == "ColumnMatchExercise" for e in exs)

    def test_empty_text_returns_empty(self):
        nlp = make_mock_nlp()
        assert generate_exercises("   ", nlp=nlp) == []

    def test_default_types_cover_all_plaintext_derivable(self):
        # A floor, not an exact list: new types are added regularly; every one
        # must have a class (and so REQUIRED_LAYERS) — see test_layers.py.
        from latincy_learn.generation import _TYPE_CLASS

        assert set(ALL_TYPES) >= {
            "mc_cloze", "free_response", "semantic_pair",
            "free_translation", "morph_parse", "double_cloze", "dep_click",
            "who_is_who", "column_match", "match_madness", "odd_one_out",
        }
        assert set(ALL_TYPES) <= set(_TYPE_CLASS)
        assert "tile_assembly" not in ALL_TYPES     # parallel-text input contract


class TestVocabExercisePassageRooted:
    def test_passage_lexicon_takes_priority(self):
        """Passage-derived pairs are used as exercise content, not global vocab."""
        lex = {"fecit": "facio", "tulit": "fero", "cepit": "capio", "egit": "ago"}
        ex = make_vocab_exercise(lexicon=lex, num_pairs=4)
        pres = ex.present()
        for form in pres["l2_column"]:
            assert form in lex

    def test_transparent_pairs_yield_no_exercise(self):
        """Regularly inflected form->lemma pairs give the match away — a passage
        offering only those produces no vocab drill (never starter filler)."""
        lex = {"aquam": "aqua", "terras": "terra", "narrantur": "narro", "bella": "bellum"}
        assert make_vocab_exercise(lexicon=lex, num_pairs=4) is None
        assert make_match_madness_exercise(lexicon=lex, num_pairs=4) is None


# -- salience scorer -----------------------------------------------------------

from latincy_learn.generation import salience, select_salient_target  # noqa: E402


def _tok(text, pos="NOUN", ent_iob="O", ent_type="", i=0):
    t = make_mock_token(text, pos=pos, i=i)
    t.ent_iob_ = ent_iob
    t.ent_type_ = ent_type
    return t


class TestSalience:
    def test_function_words_score_zero(self):
        assert salience(_tok("et", pos="CCONJ")) == 0.0

    def test_content_word_scores_positive(self):
        assert salience(_tok("poeta", pos="NOUN")) > 0

    def test_propn_excluded_when_disallowed(self):
        assert salience(_tok("Perseus", pos="PROPN"), allow_propn=False) == 0.0
        assert salience(_tok("Perseus", pos="PROPN"), allow_propn=True) > 0

    def test_entity_boost(self):
        plain = _tok("rex", pos="NOUN", ent_iob="O", ent_type="")
        ent = _tok("Roma", pos="PROPN", ent_iob="B", ent_type="LOC")
        # Entity (super-content) outscores a plain content noun of equal base-ish.
        assert salience(ent) > salience(_tok("Roma", pos="PROPN", ent_iob="O"))
        assert salience(plain) > 0

    def test_short_or_nonalpha_zero(self):
        assert salience(_tok("ab", pos="NOUN")) == 0.0


class TestSelectSalientTarget:
    def test_skips_zero_salience(self):
        doc = make_mock_doc([_tok("et", pos="CCONJ", i=0), _tok("rex", pos="NOUN", i=1)])
        assert select_salient_target(doc) == 1

    def test_predicate_filters(self):
        doc = make_mock_doc([_tok("rex", pos="NOUN", i=0), _tok("dux", pos="NOUN", i=1)])
        idx = select_salient_target(doc, predicate=lambda t: t.text == "dux")
        assert idx == 1

    def test_none_when_no_candidates(self):
        doc = make_mock_doc([_tok("et", pos="CCONJ", i=0)])
        assert select_salient_target(doc) is None


# -- glosses: real Latin -> English vocab drills ------------------------------

from latincy_learn.generation import _select_vocab_pairs, _short_gloss  # noqa: E402


class TestGlossVocab:
    def test_short_gloss_trims_senses(self):
        # Regression: _short_gloss uses re; a missing import once silently
        # swallowed every gloss. Exercise it directly.
        assert _short_gloss("wish, want, prefer, hope, desire") == "wish, want, prefer"
        assert _short_gloss("kill/murder") == "kill/murder"     # one sense: "/" is not split
        assert _short_gloss("poet") == "poet"

    def test_select_vocab_prefers_glosses(self):
        glosses = {"poetis": "poet", "filius": "son", "deorum": "of the gods", "matre": "mother"}
        sel, instr = _select_vocab_pairs(4, glosses=glosses)
        assert instr == "Match each Latin word to its English meaning."
        assert sel["poetis"] == "poet"
        # multi-word English target accepted (only the form must be alphabetic)
        assert sel["deorum"] == "of the gods"

    def test_select_vocab_falls_back_to_lemma_with_honest_instruction(self):
        # Stem-changing pairs only — transparent inflection is filtered out.
        lexicon = {"fecit": "facio", "tulit": "fero", "deorum": "deus", "cepit": "capio"}
        sel, instr = _select_vocab_pairs(4, lexicon=lexicon)
        assert instr == "Match each inflected form to its dictionary form (lemma)."
        assert sel["fecit"] == "facio"

    def test_make_vocab_exercise_uses_glosses(self):
        glosses = {"poetis": "poet", "filius": "son", "deorum": "of the gods", "matre": "mother"}
        ex = make_vocab_exercise(glosses=glosses, num_pairs=4)
        pres = ex.present()
        assert pres["instruction"] == "Match each Latin word to its English meaning."
        assert set(pres["l1_column"]) <= {"poet", "son", "of the gods", "mother"}
