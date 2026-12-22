"""Tests for the txtd/txt reader (decoupled from any reading app)."""
from latincy_learn.data.txtd import parse_txtd, iter_text_files

TXTD = """---
author: Marcus Tullius Cicero
work: Laelius de Amicitia
genre: philosophy
date: -44
speakers: [Fannius, Scaevola, Laelius]
note: "speakers marked with @Name:"
---

--- 1

@Laelius: Quintus Mucius augur multa narrare solebat.

--- 2

Cum saepe multa, tum memini domi sedentem.
"""


class TestParseTxtd:
    def test_extracts_front_matter(self):
        meta, _ = parse_txtd(TXTD)
        assert meta["author"] == "Marcus Tullius Cicero"
        assert meta["work"] == "Laelius de Amicitia"
        assert meta["date"] == "-44"
        assert meta["speakers"] == ["Fannius", "Scaevola", "Laelius"]

    def test_strips_section_markers_and_speakers(self):
        _, text = parse_txtd(TXTD)
        assert "---" not in text
        assert "@Laelius" not in text
        assert "Quintus Mucius augur" in text
        assert "Cum saepe multa" in text

    def test_plain_text_no_front_matter(self):
        meta, text = parse_txtd("Gallia est omnis divisa in partes tres.")
        assert meta == {}
        assert text == "Gallia est omnis divisa in partes tres."


class TestIterTextFiles:
    def test_finds_txt_and_txtd(self, tmp_path):
        (tmp_path / "a.txt").write_text("alpha")
        (tmp_path / "b.txtd").write_text("beta")
        (tmp_path / "c.md").write_text("ignore")
        names = [p.name for p in iter_text_files(tmp_path)]
        assert names == ["a.txt", "b.txtd"]
