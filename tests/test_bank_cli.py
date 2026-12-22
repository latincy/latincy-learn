"""Tests for latincy-learn-generate-bank CLI command."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import make_mock_nlp, make_mock_token
from latincy_learn.bank import generate_bank


def _function_word_nlp(text: str):
    """A mock nlp whose only tokens for *text* are function words (no content)."""
    tokens = [
        make_mock_token("et", lemma="et", pos="CCONJ", i=0),
        make_mock_token("in", lemma="in", pos="ADP", i=1),
    ]
    return make_mock_nlp({text: tokens})


class TestGenerateBank:
    def test_generate_bank_writes_json(self, tmp_path):
        """generate_bank produces a valid JSON file with exercises."""
        output = tmp_path / "bank.json"
        nlp = make_mock_nlp()  # multiword -> DEFAULT_TOKENS (has content words)
        sentences = [MagicMock(text="Gallia est omnis divisa")]

        generate_bank(
            nlp=nlp,
            sentences=sentences,
            vocab_data=None,
            output_path=str(output),
            count_per_type=2,
        )

        assert output.exists()
        bank = json.loads(output.read_text())
        assert {"exercises", "generated_at", "exercise_count"} <= bank.keys()
        assert len(bank["exercises"]) > 0
        assert bank["exercise_count"] == len(bank["exercises"])

    def test_generate_bank_skips_failed_exercises(self, tmp_path):
        """A passage with no content words yields an empty bank (nothing forced)."""
        output = tmp_path / "bank.json"
        nlp = _function_word_nlp("et in")

        generate_bank(
            nlp=nlp,
            sentences=[MagicMock(text="et in")],
            vocab_data=None,
            output_path=str(output),
            count_per_type=2,
        )

        bank = json.loads(output.read_text())
        assert bank["exercises"] == []
        assert bank["exercise_count"] == 0

    def test_generate_bank_returns_bank_dict(self, tmp_path):
        """generate_bank returns the bank dict that was written."""
        output = tmp_path / "bank.json"
        nlp = _function_word_nlp("et in")

        result = generate_bank(
            nlp=nlp,
            sentences=[MagicMock(text="et in")],
            vocab_data=None,
            output_path=str(output),
            count_per_type=1,
        )

        assert isinstance(result, dict)
        assert "generated_at" in result
        assert "exercise_count" in result
        assert "exercises" in result


class TestGenerateBankCLI:
    def test_cli_help(self):
        """latincy-learn-generate-bank --help exits cleanly."""
        result = subprocess.run(
            [sys.executable, "-m", "latincy_learn.bank", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "generate" in result.stdout.lower() or "bank" in result.stdout.lower()

    def test_cli_has_output_option(self):
        """CLI accepts --output flag."""
        result = subprocess.run(
            [sys.executable, "-m", "latincy_learn.bank", "--help"],
            capture_output=True,
            text=True,
        )
        assert "--output" in result.stdout

    def test_cli_has_count_option(self):
        """CLI accepts --count flag."""
        result = subprocess.run(
            [sys.executable, "-m", "latincy_learn.bank", "--help"],
            capture_output=True,
            text=True,
        )
        assert "--count" in result.stdout

    def test_cli_has_model_option(self):
        """CLI accepts --model flag."""
        result = subprocess.run(
            [sys.executable, "-m", "latincy_learn.bank", "--help"],
            capture_output=True,
            text=True,
        )
        assert "--model" in result.stdout

    def test_cli_has_source_option(self):
        """CLI accepts --source flag."""
        result = subprocess.run(
            [sys.executable, "-m", "latincy_learn.bank", "--help"],
            capture_output=True,
            text=True,
        )
        assert "--source" in result.stdout

    def test_missing_corpus_exits_before_the_model_loads(self, tmp_path, capsys):
        """The default source is a corpus reader; without its corpus: a message, exit 1."""
        from latincy_learn.bank import _cli_generate_bank

        spacy = MagicMock()
        with patch("latincy_learn._model.require_spacy", return_value=spacy):
            with pytest.raises(SystemExit) as exit_info:
                _cli_generate_bank(["--reader-root", str(tmp_path / "missing"),
                                    "--output", str(tmp_path / "bank.json")])
        assert exit_info.value.code == 1
        spacy.load.assert_not_called()
        err = capsys.readouterr().err
        assert "Error:" in err and "--input FILE" in err
        assert not (tmp_path / "bank.json").exists()

    def _run(self, argv, spacy=None):
        from latincy_learn.bank import _cli_generate_bank

        spacy = spacy or MagicMock()
        with patch("latincy_learn._model.require_spacy", return_value=spacy):
            with pytest.raises(SystemExit) as exit_info:
                _cli_generate_bank(argv)
        return exit_info.value.code, spacy

    def test_unreadable_or_empty_input_exits_before_the_model_loads(self, tmp_path, capsys):
        code, spacy = self._run(["--source", "text", "--input", str(tmp_path / "pasage.txt")])
        assert code == 1 and "cannot read" in capsys.readouterr().err
        spacy.load.assert_not_called()
        (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
        code, spacy = self._run(["--source", "text", "--input", str(tmp_path / "empty.txt")])
        assert code == 1 and "empty" in capsys.readouterr().err
        spacy.load.assert_not_called()

    def test_unknown_reader_gets_no_directory_hint(self, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "latincyreaders", SimpleNamespace(AnnotationLevel=None))
        code, spacy = self._run(["--reader", "persues"])
        err = capsys.readouterr().err
        assert code == 1 and "Unknown reader" in err and "--reader-root" not in err
        spacy.load.assert_not_called()

    def test_input_alone_means_text(self, tmp_path, capsys):
        """--input without --source builds from the file; no reader is opened."""
        code, spacy = self._run(["--input", str(tmp_path / "pasage.txt")])
        assert code == 1 and "cannot read" in capsys.readouterr().err

    @pytest.mark.parametrize("argv", [["--source", "reader", "--input", "p.txt"],
                                      ["--input", "p.txt", "--reader", "proiel"],
                                      ["--source", "text", "--input", "p.txt", "--reader-root", "ud"]])
    def test_conflicting_sources_are_refused(self, capsys, argv):
        """One of the two sources would be silently ignored."""
        code, spacy = self._run(argv)
        assert code == 2 and "cannot be combined with" in capsys.readouterr().err
        spacy.load.assert_not_called()

    def test_missing_model_names_the_wheel(self, tmp_path, capsys):
        (tmp_path / "p.txt").write_text("Gallia est omnis divisa in partes tres.", encoding="utf-8")
        spacy = MagicMock()
        spacy.load.side_effect = OSError("[E050] Can't find model")
        code, _ = self._run(["--source", "text", "--input", str(tmp_path / "p.txt")], spacy)
        err = capsys.readouterr().err
        assert code == 1 and "not found" in err and "la_core_web_lg-" in err and "spacy download" not in err

    def test_text_source_without_input_exits_before_the_model_loads(self, capsys):
        from latincy_learn.bank import _cli_generate_bank

        spacy = MagicMock()
        with patch("latincy_learn._model.require_spacy", return_value=spacy):
            with pytest.raises(SystemExit) as exit_info:
                _cli_generate_bank(["--source", "text"])
        assert exit_info.value.code == 1
        spacy.load.assert_not_called()
        assert "--input" in capsys.readouterr().err

    def test_cli_writes_output(self, tmp_path):
        """latincy-learn-generate-bank writes a JSON file (using mocked NLP)."""
        pytest.skip("Integration test -- requires spaCy model")


class TestPreviewBank:
    def test_preview_formats_cloze(self, tmp_path, capsys):
        from latincy_learn.bank import preview_bank

        bank_file = tmp_path / "bank.json"
        bank_file.write_text(json.dumps({
            "generated_at": "2026-02-15T00:00:00+00:00",
            "exercise_count": 1,
            "exercises": [{
                "id": "mc_cloze_001",
                "type": "cloze_mc",
                "display": {
                    "sentence": "______ est omnis divisa",
                    "options": ["Gallia", "Roma", "Italia", "Hispania"],
                    "instruction": "Choose the word that best completes the sentence.",
                },
                "correct_answer": "Gallia",
                "correct_index": 0,
                "metadata": {"target_lemma": "gallia", "target_pos": "PROPN"},
            }],
        }))

        preview_bank(str(bank_file))
        captured = capsys.readouterr()

        assert "mc_cloze_001" in captured.out
        assert "Gallia" in captured.out
        assert "______" in captured.out

    def test_preview_summary_stats(self, tmp_path, capsys):
        from latincy_learn.bank import preview_bank

        bank_file = tmp_path / "bank.json"
        bank_file.write_text(json.dumps({
            "generated_at": "2026-02-15T00:00:00+00:00",
            "exercise_count": 2,
            "exercises": [
                {"id": "mc_cloze_001", "type": "cloze_mc", "display": {"sentence": "test"}, "correct_answer": "x", "metadata": {}},
                {"id": "match_001", "type": "column_match", "display": {"l2_column": []}, "pairs": [], "metadata": {}},
            ],
        }))

        preview_bank(str(bank_file))
        captured = capsys.readouterr()

        assert "2 exercises" in captured.out.lower() or "2" in captured.out


def test_bank_input_drops_a_byte_order_mark(tmp_path):
    from latincy_learn.bank import _cli_generate_bank

    (tmp_path / "p.txt").write_bytes("\ufeffGallia est omnis divisa in partes tres.".encode("utf-8"))
    seen = []
    with patch("latincy_learn._model.require_spacy", return_value=MagicMock()), \
         patch("latincy_learn.bank.bank_from_text", lambda text, **kw: seen.append(text) or {"exercise_count": 0}), \
         patch("latincy_learn.generation.ensure_whitakers", return_value=False):
        _cli_generate_bank(["--input", str(tmp_path / "p.txt"), "--output", str(tmp_path / "b.json")])
    assert seen == ["Gallia est omnis divisa in partes tres."]


def test_no_words_dir_means_no_word_list_data(tmp_path):
    """Without --words-dir the bank gets vocab_data=None (an empty one would mark the
    ppmi layer present and semantic_pair would be reported available but make nothing)."""
    from latincy_learn.bank import _cli_generate_bank

    (tmp_path / "p.txt").write_text("Gallia est omnis divisa in partes tres.", encoding="utf-8")
    seen = {}

    def fake_bank_from_text(text, **kw):
        seen.update(kw)
        return {"exercise_count": 0}

    with patch("latincy_learn._model.require_spacy", return_value=MagicMock()), \
         patch("latincy_learn.bank.bank_from_text", fake_bank_from_text), \
         patch("latincy_learn.generation.ensure_whitakers", return_value=False) as ew:
        _cli_generate_bank(["--source", "text", "--input", str(tmp_path / "p.txt"),
                            "--output", str(tmp_path / "b.json")])
    assert seen["vocab_data"] is None
    ew.assert_called_once()
