"""Recall (pattern dictation from memory) + the nav site's results page."""
from __future__ import annotations

from latincy_learn.bank import serialize_exercise
from latincy_learn.exercises.recall import RecallExercise, align, words_of
from latincy_learn.generation import available_types
from latincy_learn.textbook import make_recall_exercise
from tests.conftest import PERSEUS, make_parsed


def test_words_and_alignment():
    assert words_of("Danae , filium peperit .") == ["Danae", "filium", "peperit"]
    ops = align(["Danae", "filium", "Perseum", "peperit"], ["danae", "Perseum", "filium", "peperit"])
    assert [o["op"] for o in ops][0] == "equal" and any(o["op"] != "equal" for o in ops)


def test_exercise_grading_is_folded_and_wordwise():
    ex = RecallExercise()
    ex.prepare(tokens=["Arcam", "Danae", "timebat", "."])
    assert ex.present()["study_seconds"] == 3 + 0.6 * 3
    assert ex.evaluate("arcam danae timebat").correct           # case + punctuation ignored
    r = ex.evaluate("Arcam timebat")
    assert not r.correct and r.detail["words_right"] == 2 and r.detail["words_expected"] == 3
    d = serialize_exercise(ex, "recall_001")
    assert d["words"] == ["Arcam", "Danae", "timebat"]


def test_factory_length_window():
    nlp, s = make_parsed(PERSEUS)
    assert make_recall_exercise(nlp, s[0]) is not None                  # 4 words
    assert make_recall_exercise(nlp, "puer currit") is None             # too short
    assert available_types(["recall"], set()) == (["recall"], {})       # text only


def test_nav_site_has_results_page(tmp_path):
    from latincy_learn.site import build_site
    from tests.conftest import make_mock_nlp

    d = tmp_path / "texts"
    d.mkdir()
    (d / "a.txt").write_text("Gallia est omnis divisa in partes tres.")
    build_site(d, tmp_path / "site", nlp=make_mock_nlp(), count_per_type=1)
    page = (tmp_path / "site" / "index.html").read_text()
    assert 'id="page-results"' in page and 'data-page="results"' in page
    assert "LatincyDrills.exportCSV" in page and "exportCSV: exportCSV" in page
    assert "source: id" in page
