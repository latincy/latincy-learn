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
