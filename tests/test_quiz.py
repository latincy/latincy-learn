"""``latincy-learn generate``: one exercise type, many different items, three outputs."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from latincy_learn import quiz
from latincy_learn.quiz import as_markdown, as_text, render, resolve_type, systematic, variety_key
from tests.test_docs import fake_doc


class TestResolveType:
    def test_name_alias_prefix(self):
        assert resolve_type("principal_parts") == "principal_parts"
        assert resolve_type("prinparts") == "principal_parts"
        assert resolve_type("ppx") == "principal_parts_extended"
        assert resolve_type("principal_parts_e") == "principal_parts_extended"
        assert resolve_type("Morph-Parse") == "morph_parse"
        assert resolve_type("syn") == "synopsis"                 # a unique prefix

    def test_unknown_or_ambiguous(self):
        with pytest.raises(ValueError, match="unknown exercise type"):
            resolve_type("zzz")
        with pytest.raises(ValueError):
            resolve_type("relative")                             # relative_pronoun / relative_rewrite

    def test_every_alias_names_a_type(self):
        assert set(quiz.ALIASES.values()) <= set(quiz.type_names())


class TestSystematic:
    def test_more_than_one_card_per_sentence_and_no_repeats(self):
        items, info = systematic(fake_doc(with_syntax=True), "morph_parse", 50, seed="q-1")
        assert len(items) > 3                                    # the doc has three sentences
        stems = [i["stem"] for i in items]
        assert len(stems) == len(set(stems)) and all(i["type"] == "morph_parse" for i in items)
        assert info["found"] == len(items) < 50 and not info["skipped"]

    def test_different_words_come_first(self):
        items, info = systematic(fake_doc(with_syntax=True), "morph_parse", 50, seed="q-2")
        keys = [variety_key(i) for i in items]
        first = keys[: info["keys"]]
        assert len(set(first)) == len(first)                     # one card per word before any second card

    def test_count_is_a_ceiling(self):
        items, _ = systematic(fake_doc(with_syntax=True), "morph_parse", 2, seed="q-3")
        assert len(items) == 2

    def test_seed_gives_the_same_quiz(self):
        a, _ = systematic(fake_doc(with_syntax=True), "morph_parse", 5, seed="same")
        b, _ = systematic(fake_doc(with_syntax=True), "morph_parse", 5, seed="same")
        assert [i["id"] for i in a] == [i["id"] for i in b]

    def test_missing_layer_is_reported_not_faked(self):
        items, info = systematic(fake_doc(), "semantic_pair", 5)
        assert items == [] and info["skipped"]["semantic_pair"]["missing"] == ["ppmi"]


PP = {"id": "principal_parts_1", "type": "principal_parts", "correct_answer": "diuisi",
      "display": {"entry": "diuido, diuidere, _____, diuisum", "tokens": ["Gallia", "est"], "target_index": 0,
                  "options": ["diuidui", "diuisi"], "instruction": "Fill the blanked slot of a dictionary entry."}}
PP_TYPED = {"id": "principal_parts_2", "type": "principal_parts", "correct_answer": "necavi",
            "display": {"entry": "neco, necare, _____, necatum", "instruction": "Fill the blanked slot of a dictionary entry."},
            "metadata": {"lemma": "neco", "options": ["necui", "necavi"]}}


def test_with_choices_shows_the_kept_options():
    from latincy_learn.quiz import render, with_choices

    q, _ = render(PP_TYPED)
    assert q == ["neco, necare, _____, necatum"]
    shown = with_choices([PP_TYPED])[0]
    assert shown["display"]["options"] == ["necui", "necavi"] and "options" not in PP_TYPED["display"]
    assert with_choices([PP])[0] is PP          # already multiple choice: unchanged


def test_with_choices_gives_the_card_its_own_id():
    from latincy_learn.bank import content_id, stem_id
    from latincy_learn.quiz import with_choices

    typed = dict(PP_TYPED, id=content_id(PP_TYPED, "principal_parts"))
    typed["stem"] = stem_id(typed, "principal_parts")
    shown = with_choices([typed])[0]
    assert shown["id"] != typed["id"] and shown["id"] == content_id(shown, "principal_parts")
    assert shown["stem"] == typed["stem"] == stem_id(shown, "principal_parts")   # same exercise, options drawn
    dup = with_choices([dict(typed, id=typed["id"] + "-2")])[0]
    assert dup["id"] == shown["id"] + "-2"


GRID = {"id": "synopsis_1", "type": "synopsis", "answer_cells": {"Pres|Act": "dat", "Past|Act": "dedit"},
        "display": {"mode": "type", "lemma": "do", "row_feature": "Tense", "rows": ["Pres", "Past"],
                    "col_feature": "Voice", "cols": ["Act"], "attested": ["Past|Act"], "chips": [],
                    "fixed": {"Person": "3"}, "instruction": "One person and number."}}
CLICK = {"id": "dep_click_1", "type": "dep_click", "correct_answer": "Haec",
         "display": {"tokens": ["Haec", "narrantur", ",", "ut", "aiunt", "."], "prompt_index": 1,
                     "instruction": "Find the subject of narrantur."}}


class TestRendering:
    def test_entry_and_options(self):
        question, answer = render(PP)
        assert question == ["diuido, diuidere, _____, diuisum", "a) diuidui   b) diuisi"] and answer == ["diuisi"]

    def test_grid_shows_given_cells_and_traditional_tense_names(self):
        question, answer = render(GRID)
        assert question[0] == "do (Person 3)"
        assert "| present |  |" in question and "| perfect | dedit |" in question    # only the given cell
        assert "| present | dat |" in answer

    def test_marked_word_and_punctuation(self):
        assert render(CLICK)[0] == ["Haec [narrantur], ut aiunt."]

    def test_worksheet_puts_the_key_last(self):
        md = as_markdown([PP, PP], "principal_parts: cicero.txt")
        body, key = md.split("## Answer key")
        assert body.startswith("# principal_parts: cicero.txt\n\nFill the blanked slot")
        assert "diuisi" in key and "1. diuido, diuidere, _____, diuisum" in body
        assert "1. diuisi" in key and "2. diuisi" in key

    def test_own_instruction_is_shown_per_card(self):
        text = as_text([CLICK, PP], "mixed")
        assert "Find the subject of narrantur." in text and text.count("Fill the blanked slot") == 1

    def test_items_are_separated_by_a_blank_line(self):
        text = as_text([PP, PP], "two")
        assert "    = diuisi\n\n 2. " in text and text.endswith("= diuisi\n")


class TestCLI:
    def _run(self, argv, doc=None):
        spacy = MagicMock()
        spacy.load.return_value = lambda text: doc
        with patch("latincy_learn._model.require_spacy", return_value=spacy), \
             patch("latincy_learn.generation.ensure_whitakers", return_value=False):
            quiz.main(argv)
        return spacy

    def test_list(self, capsys):
        quiz.main(["-e", "list"])
        out = capsys.readouterr().out
        assert "principal_parts" in out and "prinparts" in out and "lexicon" in out

    @pytest.mark.parametrize("argv, said", [
        (["-e", "zzz", "-t", "x.txt"], "unknown exercise type"),
        (["-e", "parse"], "-t FILE is required"),
        (["-e", "parse", "-t", "nowhere.txt"], "cannot read"),
        (["-e", "parse", "-t", "x.txt", "-o", "quiz.html"], ".json or .md"),
        (["-e", "parse", "-t", "x.txt", "-n", "0"], "at least 1"),
    ])
    def test_bad_input_exits_before_the_model_loads(self, argv, said, capsys):
        with pytest.raises(SystemExit) as exit_info:
            spacy = self._run(argv)
            spacy.load.assert_not_called()
        assert exit_info.value.code == 1 and said in capsys.readouterr().err

    def test_writes_listing_worksheet_and_bank(self, tmp_path, capsys):
        text = tmp_path / "p.txt"
        text.write_text("Perseus filius erat Iovis.", encoding="utf-8")
        doc = fake_doc(with_syntax=True)

        self._run(["-t", str(text), "-e", "parse", "-n", "3", "--seed", "c"], doc)
        out = capsys.readouterr()
        assert out.out.startswith("morph_parse: p.txt") and "3 morph_parse items from p.txt" in out.err

        self._run(["-t", str(text), "-e", "parse", "-n", "3", "--seed", "c", "-o", str(tmp_path / "q.md")], doc)
        assert "## Answer key" in (tmp_path / "q.md").read_text(encoding="utf-8")

        self._run(["-t", str(text), "-e", "parse", "-n", "3", "--seed", "c", "-o", str(tmp_path / "q.json")], doc)
        bank = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
        assert bank["exercise_count"] == 3 == len(bank["exercises"]) and bank["generated_at"]

    def test_fewer_than_asked_is_said(self, tmp_path, capsys):
        text = tmp_path / "p.txt"
        text.write_text("Perseus filius erat Iovis.", encoding="utf-8")
        self._run(["-t", str(text), "-e", "parse", "-n", "500"], fake_doc(with_syntax=True))
        assert "500 were asked for" in capsys.readouterr().err

    def test_quiz_cli_dispatches_generate(self, capsys):
        from latincy_learn.cli import main

        main(["generate", "-e", "list"])
        assert "morph_parse" in capsys.readouterr().out


def test_terminal_quiz_lists_only_modes_that_work_without_word_lists(capsys):
    """pair reads word-list collocations, which ship with nothing: unlisted.
    vocab and match draw on the passage and latincy-lexicon: listed."""
    from latincy_learn import cli

    with pytest.raises(SystemExit):
        cli.main(["--help"])
    usage = capsys.readouterr().out
    assert "{vocab,cloze,free,match,translate,tile,comprehension,mixed}" in usage
    assert "pair" not in usage and "--words-dir" not in usage


def test_terminal_vocab_needs_a_corpus_not_a_word_list(capsys, tmp_path):
    """Without a corpus the vocab mode stops on it, before any model load."""
    from latincy_learn import cli

    with patch.object(cli, "_load_spacy_model") as load, pytest.raises(SystemExit):
        cli.main(["--mode", "vocab", "--reader-root", str(tmp_path / "missing")])
    out = capsys.readouterr().out
    assert "Error:" in out and "--words-dir" not in out
    load.assert_not_called()


def test_terminal_quiz_reads_any_plaintext(monkeypatch, tmp_path):
    """--input FILE: the quiz's sentences are the file's, split before the model loads."""
    pytest.importorskip("spacy")
    from latincy_learn import cli

    (tmp_path / "bg.txt").write_text(
        "Gallia est omnis divisa in partes tres. Quarum unam incolunt Belgae, aliam Aquitani.",
        encoding="utf-8")
    seen = []
    monkeypatch.setattr(cli, "_load_spacy_model", lambda name: MagicMock())
    monkeypatch.setattr(cli, "ensure_whitakers", lambda nlp: False)
    monkeypatch.setattr(cli, "reader_sentences", lambda args: pytest.fail("reader opened"))
    monkeypatch.setattr(cli, "run_vocab_question",
                        lambda v, nlp, logger, sentences: seen.append([s.text for s in sentences]) or True)
    cli.main(["--mode", "vocab", "--count", "1", "--input", str(tmp_path / "bg.txt")])
    assert seen == [["Gallia est omnis divisa in partes tres.",
                     "Quarum unam incolunt Belgae, aliam Aquitani."]]


def test_terminal_quiz_input_drops_a_byte_order_mark(monkeypatch, tmp_path):
    """A file saved as "UTF-8 with BOM" must not put U+FEFF on the first word."""
    pytest.importorskip("spacy")
    from latincy_learn import cli

    (tmp_path / "bg.txt").write_bytes("\ufeffGallia est omnis divisa in partes tres.".encode("utf-8"))
    seen = []
    monkeypatch.setattr(cli, "_load_spacy_model", lambda name: MagicMock())
    monkeypatch.setattr(cli, "ensure_whitakers", lambda nlp: False)
    monkeypatch.setattr(cli, "run_vocab_question",
                        lambda v, nlp, logger, sentences: seen.append([s.text for s in sentences]) or True)
    cli.main(["--mode", "vocab", "--count", "1", "--input", str(tmp_path / "bg.txt")])
    assert seen == [["Gallia est omnis divisa in partes tres."]]


@pytest.mark.parametrize("extra", [["--reader", "proiel"], ["--reader-root", "ud"], ["--fileids", "*.conllu"],
                                   ["--download"]])
def test_terminal_quiz_input_refuses_reader_options(capsys, extra):
    """--input with a reader option would silently ignore one of them."""
    from latincy_learn import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["--mode", "vocab", "--input", "bg.txt", *extra])
    assert e.value.code == 2 and f"cannot be combined with {extra[0]}" in capsys.readouterr().err


def test_mixed_mode_hands_cloze_the_option_pool(monkeypatch):
    """The mixed mode's list of question kinds once overwrote the cloze options
    (both were ``pool``): every cloze or pair question in a mixed quiz crashed."""
    from types import SimpleNamespace

    from latincy_learn import cli

    options = [{"pos": "NOUN", "name": False, "text": "lupus"}]
    seen = []
    monkeypatch.setattr(cli, "reader_sentences", lambda args: [SimpleNamespace(text="Lupus venit.")])
    monkeypatch.setattr(cli, "_load_spacy_model", lambda name: MagicMock())
    monkeypatch.setattr(cli, "ensure_whitakers", lambda nlp: False)
    monkeypatch.setattr(cli, "option_pool", lambda nlp, sentences: options)
    monkeypatch.setattr(cli.random, "choice", lambda seq: "cloze")
    monkeypatch.setattr(cli, "run_cloze_question", lambda nlp, s, v, log, pool: seen.append(pool) or True)
    cli.main(["--mode", "mixed", "--count", "2"])
    assert seen == [options, options]


class TestPassageVocab:
    """Terminal vocab/match drills read a stretch of the corpus, not a word list."""

    @staticmethod
    def _sentences(n):
        from types import SimpleNamespace
        return [SimpleNamespace(text=f"s{i}") for i in range(n)]

    def test_glosses_and_lemmas_come_from_one_window(self, monkeypatch):
        from latincy_learn import cli

        seen = {}
        monkeypatch.setattr(cli, "passage_glosses", lambda nlp, text: seen.setdefault("g", list(text)) and {"aqua": "water"})
        monkeypatch.setattr(cli, "passage_lexicon", lambda nlp, text: seen.setdefault("l", list(text)) and {"fecit": "facio"})

        def make(vocab_data, nlp=None, lexicon=None, glosses=None):
            seen["kw"] = (lexicon, glosses)
            return "drill"

        nlp = MagicMock()
        assert cli._passage_vocab_exercise(make, None, nlp, self._sentences(40)) == "drill"
        assert seen["g"] == seen["l"] and len(seen["g"]) == cli._VOCAB_WINDOW
        assert seen["kw"] == ({"fecit": "facio"}, {"aqua": "water"})

    def test_one_parse_per_sentence(self, monkeypatch):
        """passage_glosses and passage_lexicon share the parsed docs."""
        from latincy_learn import cli

        def read_all(nlp, text):
            for t in text:
                nlp(t)
            return {"aqua": "water"}

        monkeypatch.setattr(cli, "passage_glosses", read_all)
        monkeypatch.setattr(cli, "passage_lexicon", read_all)
        nlp = MagicMock()
        cli._passage_vocab_exercise(lambda *a, **k: "drill", None, nlp, self._sentences(5))
        assert nlp.call_count == 5

    def test_no_passage_and_no_word_list_means_no_drill(self, monkeypatch):
        """Not the built-in starter list: the drill is about the text or nothing."""
        from latincy_learn import cli
        from latincy_learn.data.vocabulary import VocabularyData

        monkeypatch.setattr(cli, "passage_glosses", lambda nlp, text: {})
        monkeypatch.setattr(cli, "passage_lexicon", lambda nlp, text: {})
        make = MagicMock()
        assert cli._passage_vocab_exercise(make, VocabularyData(), MagicMock(), self._sentences(5)) is None
        assert cli._passage_vocab_exercise(make, VocabularyData(), None, None) is None
        make.assert_not_called()

    def test_lexicon_glosses_make_a_latin_to_english_drill(self, monkeypatch):
        from latincy_learn import cli
        from latincy_learn.generation import _INSTR_GLOSS

        glosses = {"aquam": "water", "terram": "earth", "ignem": "fire", "ventum": "wind"}
        monkeypatch.setattr(cli, "passage_glosses", lambda nlp, text: glosses)
        monkeypatch.setattr(cli, "passage_lexicon", lambda nlp, text: {})
        for make in (cli.make_vocab_exercise, cli.make_match_madness_exercise):
            ex = cli._passage_vocab_exercise(make, None, MagicMock(), self._sentences(5))
            shown = ex.present()
            assert shown["instruction"] == _INSTR_GLOSS
            assert sorted(shown["l2_column"]) == sorted(glosses)

    def test_passage_drill_never_draws_on_the_word_list(self, monkeypatch):
        """Too few passage pairs: no drill from that window, not one padded
        with word-list entries; the word list comes only as the last resort."""
        from latincy_learn import cli
        from latincy_learn.generation import _INSTR_LEMMA

        words = MagicMock(has_lookups=True,
                          lookup_lemmas={f"tul{c}t": "fero" for c in "aeiou"} | {"fecit": "facio", "egit": "ago"})
        monkeypatch.setattr(cli, "passage_glosses", lambda nlp, text: {"aquam": "water"})
        monkeypatch.setattr(cli, "passage_lexicon", lambda nlp, text: {})
        calls = []

        def make(vocab_data, nlp=None, lexicon=None, glosses=None):
            calls.append(vocab_data)
            return cli.make_vocab_exercise(vocab_data, nlp=nlp, lexicon=lexicon, glosses=glosses)

        ex = cli._passage_vocab_exercise(make, words, MagicMock(), self._sentences(5))
        assert calls[:-1] == [None] * cli._MAX_ATTEMPTS and calls[-1] is words
        assert ex.present()["instruction"] == _INSTR_LEMMA

    def test_runner_skips_when_there_is_no_drill(self, monkeypatch):
        from latincy_learn import cli

        monkeypatch.setattr(cli, "_passage_vocab_exercise", lambda *a: None)
        assert cli.run_vocab_question(None, nlp=None, sentences=[]) is None
        assert cli.run_match_madness_question(None, nlp=None, sentences=[]) is None


def test_terminal_translate_glosses_from_the_lexicon(monkeypatch):
    """The terminal quiz has no word-list glosses: it passes an empty PassageGlosses,
    so every passage word takes its own lexicon gloss."""
    from types import SimpleNamespace

    from latincy_learn import cli
    from latincy_learn.generation import PassageGlosses

    seen = {}

    def fake(nlp, text, vocab_data, **kw):
        seen.update(kw)
        return None

    monkeypatch.setattr(cli, "make_translation_exercise", fake)
    assert cli.run_translation_question(None, [SimpleNamespace(text="Lupus venit.")], None, None) is None
    assert isinstance(seen["passage_glosses"], PassageGlosses) and not seen["passage_glosses"]
