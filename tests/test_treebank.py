"""Tests for treebank discovery and sentence loading."""
from __future__ import annotations

import pytest

from latincy_learn.data.treebank import (
    TREEBANK_NAMES,
    discover_treebanks,
    load_treebank_sentences,
)


SAMPLE_CONLLU = """\
# sent_id = s1
# text = Gallia est omnis divisa in partes tres.
1\tGallia\tGallia\tPROPN\t_\tCase=Nom\t4\tnsubj\t_\t_
2\test\tsum\tAUX\t_\t_\t4\tcop\t_\t_
3\tomnis\tomnis\tADJ\t_\t_\t4\tamod\t_\t_
4\tdivisa\tdivido\tVERB\t_\t_\t0\troot\t_\t_
5\tin\tin\tADP\t_\t_\t6\tcase\t_\t_
6\tpartes\tpars\tNOUN\t_\t_\t4\tobl\t_\t_
7\ttres\ttres\tNUM\t_\t_\t6\tnummod\t_\tSpaceAfter=No
8\t.\t.\tPUNCT\t_\t_\t4\tpunct\t_\t_

# sent_id = s2
# text = Arma virumque cano.
1\tArma\tarma\tNOUN\t_\t_\t3\tobj\t_\t_
2\tvirumque\tvir\tNOUN\t_\t_\t1\tconj\t_\t_
3\tcano\tcano\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_

# sent_id = s3
# text = Ab urbe condita.
1\tAb\tab\tADP\t_\t_\t2\tcase\t_\t_
2\turbe\turbs\tNOUN\t_\t_\t0\troot\t_\t_
3\tcondita\tcondo\tVERB\t_\t_\t2\tamod\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_

# sent_id = s4
# text = Veni vidi vici.
1\tVeni\tvenio\tVERB\t_\t_\t0\troot\t_\t_
2\tvidi\tvideo\tVERB\t_\t_\t1\tconj\t_\t_
3\tvici\tvinco\tVERB\t_\t_\t1\tconj\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_

# sent_id = s5
# text = Et tu Brute.
1\tEt\tet\tCCONJ\t_\t_\t2\tcc\t_\t_
2\ttu\ttu\tPRON\t_\t_\t0\troot\t_\t_
3\tBrute\tBrutus\tPROPN\t_\t_\t2\tvocative\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_
"""


@pytest.fixture
def mock_ud_dir(tmp_path):
    """Create a mock UD directory with Perseus and PROIEL treebanks."""
    perseus_dir = tmp_path / "UD_Latin-Perseus"
    perseus_dir.mkdir()
    (perseus_dir / "la_perseus-ud-train.conllu").write_text(
        SAMPLE_CONLLU, encoding="utf-8"
    )

    proiel_dir = tmp_path / "UD_Latin-PROIEL"
    proiel_dir.mkdir()
    (proiel_dir / "la_proiel-ud-train.conllu").write_text(
        SAMPLE_CONLLU, encoding="utf-8"
    )

    return tmp_path


class TestDiscoverTreebanks:
    def test_finds_available_treebanks(self, mock_ud_dir):
        found = discover_treebanks(mock_ud_dir)
        assert "perseus" in found
        assert "proiel" in found
        assert "ittb" not in found  # Not created in fixture

    def test_returns_conllu_paths(self, mock_ud_dir):
        found = discover_treebanks(mock_ud_dir)
        assert len(found["perseus"]) == 1
        assert found["perseus"][0].suffix == ".conllu"

    def test_empty_dir_not_found(self, tmp_path):
        found = discover_treebanks(tmp_path)
        assert len(found) == 0


class TestLoadTreebankSentences:
    def test_loads_sentences(self, mock_ud_dir):
        sentences = load_treebank_sentences("perseus", ud_dir=mock_ud_dir)
        texts = [s.text for s in sentences]
        assert "Gallia est omnis divisa in partes tres." in texts

    def test_filters_by_min_tokens(self, mock_ud_dir):
        sentences = load_treebank_sentences(
            "perseus", ud_dir=mock_ud_dir, min_tokens=5
        )
        # "Veni vidi vici." (3 tokens + period = 4 words), "Et tu Brute." = 4
        # "Ab urbe condita." = 3, "Arma virumque cano." = 4 should be filtered
        for s in sentences:
            assert len(s.text.split()) >= 5

    def test_filters_by_max_tokens(self, mock_ud_dir):
        sentences = load_treebank_sentences(
            "perseus", ud_dir=mock_ud_dir, max_tokens=4
        )
        for s in sentences:
            assert len(s.text.split()) <= 4

    def test_unknown_treebank_raises_value_error(self, mock_ud_dir):
        with pytest.raises(ValueError, match="Unknown treebank"):
            load_treebank_sentences("fake", ud_dir=mock_ud_dir)

    def test_missing_treebank_raises_file_not_found(self, mock_ud_dir):
        with pytest.raises(FileNotFoundError):
            load_treebank_sentences("ittb", ud_dir=mock_ud_dir)

    def test_treebank_names_constant(self):
        assert "perseus" in TREEBANK_NAMES
        assert "proiel" in TREEBANK_NAMES
        assert "ittb" in TREEBANK_NAMES
        assert "llct" in TREEBANK_NAMES
        assert "udante" in TREEBANK_NAMES
