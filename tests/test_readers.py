"""Sentences from latincy-readers corpus readers, and from plaintext."""
from __future__ import annotations

import sys
import types
from argparse import Namespace

import pytest

from latincy_learn.data.readers import (
    READERS_HINT,
    open_reader,
    reader_sentences,
    sentences_from_reader,
)


class _Level:
    MINIMAL = "minimal"


def _fake_readers(monkeypatch):
    """A stand-in ``latincyreaders`` with one reader of each constructor kind."""
    made = []

    class DownloadingReader:          # like the UD readers: root optional, the rest via **kwargs
        def __init__(self, root=None, fileids=None, auto_download=True, **kwargs):
            made.append(dict(root=root, fileids=fileids, auto_download=auto_download, **kwargs))

        def sents(self, fileids=None, as_text=False):
            yield from ()

    class LocalReader:                # like PlaintextReader: a local corpus, root required
        def __init__(self, root, fileids=None, annotation_level="full"):
            made.append(dict(root=root, fileids=fileids, annotation_level=annotation_level))

        def sents(self, fileids=None, as_text=False):
            yield from ()

    class CombinedReader:             # like LatinUDReader: no root, fileids or annotation level
        def __init__(self, treebanks=None, auto_download=True):
            made.append(dict(treebanks=treebanks, auto_download=auto_download))

        def sents(self, treebanks=None, as_text=False):
            yield from ()

    class IdsReader:                  # like ProjectGutenbergReader: an argument the CLI cannot give
        def __init__(self, ids, cache_dir=None, **kwargs):
            pytest.fail("opened without its ids")

        def sents(self, fileids=None, as_text=False):
            yield from ()

    class JoinedReader(IdsReader):    # like latincyreaders' CombinedReader: takes reader objects
        def __init__(self, *readers, prefixes=None):
            pytest.fail("opened without readers")

    mod = types.SimpleNamespace(
        AnnotationLevel=_Level, DownloadingReader=DownloadingReader, LocalReader=LocalReader,
        CombinedReader=CombinedReader, IdsReader=IdsReader, JoinedReader=JoinedReader,
        AnnotationLevelNotAReader=object,
    )
    monkeypatch.setitem(sys.modules, "latincyreaders", mod)
    return made


class TestSentencesFromReader:
    class Reader:
        def __init__(self, sents):
            self._sents, self.calls = sents, []

        def sents(self, fileids=None, as_text=False):
            self.calls.append((fileids, as_text))
            yield from self._sents

    def test_text_only_kept_by_length(self):
        reader = self.Reader(["Gallia est  omnis\ndivisa in partes tres.", "Veni, vidi.", "x " * 30])
        out = sentences_from_reader(reader, fileids="bg.txt")
        assert [s.text for s in out] == ["Gallia est omnis divisa in partes tres."]
        assert out[0].source == "Reader"
        assert reader.calls == [("bg.txt", True)]

    def test_a_reader_that_does_not_select_files(self):
        """LatinUDReader.sents takes treebanks, not fileids: called without them."""
        class ByTreebank:
            def sents(self, treebanks=None, as_text=False):
                yield "Gallia est omnis divisa in partes tres."

        assert [s.text for s in sentences_from_reader(ByTreebank())] == [
            "Gallia est omnis divisa in partes tres."]
        with pytest.raises(ValueError, match="does not select files"):
            sentences_from_reader(ByTreebank(), fileids="x.conllu")

    def test_bounds_are_the_callers(self):
        reader = self.Reader(["Veni, vidi, vici."])
        assert [s.text for s in sentences_from_reader(reader, min_tokens=1)] == ["Veni, vidi, vici."]


class TestOpenReader:
    def test_without_latincy_readers_names_the_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "latincyreaders", None)
        with pytest.raises(ImportError, match=r"\[readers\]"):
            open_reader("perseus")
        assert "latincy-learn[readers]" in READERS_HINT

    def test_unknown_names_are_refused(self, monkeypatch):
        _fake_readers(monkeypatch)
        for name in ("persues", "AnnotationLevel", "AnnotationLevelNotAReader"):
            with pytest.raises(ValueError, match="Unknown reader"):
                open_reader(name)

    def test_minimal_level_and_no_download_unless_asked(self, monkeypatch):
        made = _fake_readers(monkeypatch)
        open_reader("DownloadingReader")
        open_reader("DownloadingReader", download=True, fileids="*.conllu")
        assert made == [
            dict(root=None, fileids=None, auto_download=False, annotation_level="minimal"),
            dict(root=None, fileids="*.conllu", auto_download=True, annotation_level="minimal"),
        ]

    def test_a_local_reader_needs_its_directory(self, monkeypatch, tmp_path):
        made = _fake_readers(monkeypatch)
        with pytest.raises(FileNotFoundError, match="--reader-root"):
            open_reader("LocalReader")
        with pytest.raises(FileNotFoundError, match="not found"):
            open_reader("LocalReader", root=tmp_path / "missing")
        open_reader("LocalReader", root=tmp_path)
        assert made == [dict(root=str(tmp_path), fileids=None, annotation_level="minimal")]

    def test_options_a_reader_does_not_take_are_refused(self, monkeypatch, tmp_path):
        made = _fake_readers(monkeypatch)
        with pytest.raises(ValueError, match="--fileids"):
            open_reader("CombinedReader", fileids="*.conllu")
        with pytest.raises(ValueError, match="--reader-root"):
            open_reader("CombinedReader", root=tmp_path)
        open_reader("CombinedReader")
        assert made == [dict(treebanks=None, auto_download=False)]

    @pytest.mark.parametrize("name, needs", [("IdsReader", "ids"), ("JoinedReader", "readers")])
    def test_a_reader_the_options_cannot_open_says_so(self, monkeypatch, tmp_path, name, needs):
        """The same answer with and without a root: never "pass --reader-root", then "not taken"."""
        _fake_readers(monkeypatch)
        for root in (None, tmp_path):
            with pytest.raises(ValueError, match=f"cannot be opened by name: it needs {needs}"):
                open_reader(name, root=root)


class TestTreebankRoot:
    """A folder of UD treebanks as root: only the reader's own treebank is read."""

    @pytest.fixture
    def opened(self, monkeypatch):
        made = _fake_readers(monkeypatch)
        sys.modules["latincyreaders"].DownloadingReader.CORPUS_URL = (
            "https://github.com/UniversalDependencies/UD_Latin-Perseus.git")
        return made

    @pytest.mark.parametrize("own", ["UD_Latin-Perseus", "ud_latin_perseus"])
    def test_own_treebank_is_picked(self, opened, tmp_path, own):
        for name in (own, "UD_Latin-ITTB", "UD_Latin-PROIEL"):
            (tmp_path / name).mkdir()
        open_reader("DownloadingReader", root=tmp_path)
        assert opened[0]["root"] == str(tmp_path / own)

    def test_only_other_treebanks_is_an_error(self, opened, tmp_path):
        (tmp_path / "UD_Latin-ITTB").mkdir()
        with pytest.raises(FileNotFoundError, match="No UD_Latin-Perseus in .*found UD_Latin-ITTB"):
            open_reader("DownloadingReader", root=tmp_path)
        assert not opened

    @pytest.mark.parametrize("own", ["UD_Latin-Perseus-master", "UD_Latin-Perseus-r2.15"])
    def test_a_suffixed_copy_is_picked(self, opened, tmp_path, own):
        for name in (own, "UD_Latin-ITTB"):
            (tmp_path / name).mkdir()
        open_reader("DownloadingReader", root=tmp_path)
        assert opened[0]["root"] == str(tmp_path / own)

    def test_two_suffixed_copies_are_an_error(self, opened, tmp_path):
        for name in ("UD_Latin-Perseus-master", "UD_Latin-Perseus-r2.15"):
            (tmp_path / name).mkdir()
        with pytest.raises(FileNotFoundError, match="More than one UD_Latin-Perseus"):
            open_reader("DownloadingReader", root=tmp_path)
        assert not opened

    def test_the_treebank_itself_is_used_as_given(self, opened, tmp_path):
        (tmp_path / "not-to-release").mkdir()
        open_reader("DownloadingReader", root=tmp_path)
        assert opened[0]["root"] == str(tmp_path)


class TestReaderSentences:
    """What the CLIs print when a corpus cannot be read."""

    @staticmethod
    def _args(reader, **kw):
        return Namespace(**{"reader": reader, "reader_root": None, "fileids": None,
                            "download": False, **kw})

    def _message(self, exc, args):
        with pytest.raises(exc) as e:
            reader_sentences(args)
        return str(e.value)

    def test_missing_corpus_names_the_ways_that_reader_has(self, monkeypatch, tmp_path):
        def missing(self, *args, **kwargs):
            raise FileNotFoundError("corpus not found")

        _fake_readers(monkeypatch)
        mod = sys.modules["latincyreaders"]
        monkeypatch.setattr(mod.DownloadingReader, "sents", missing)
        monkeypatch.setattr(mod.CombinedReader, "sents", missing)
        both = self._message(FileNotFoundError, self._args("DownloadingReader"))
        assert "--reader-root" in both and "--download" in both
        fetch = self._message(FileNotFoundError, self._args("CombinedReader"))
        assert "--download" in fetch and "--reader-root" not in fetch
        local = self._message(FileNotFoundError, self._args("LocalReader"))
        assert "--reader-root" in local and "--download" not in local
        typo = self._message(FileNotFoundError,
                             self._args("DownloadingReader", reader_root=str(tmp_path / "typo")))
        assert "not found" in typo and "--download" not in typo

    def test_reader_failures_become_printable_errors(self, monkeypatch):
        """git failures (RuntimeError) and parse errors (plain Exception) are not tracebacks."""
        class ParseError(Exception):
            pass

        _fake_readers(monkeypatch)
        cls = sys.modules["latincyreaders"].DownloadingReader
        for error in (RuntimeError("git operation failed: no network"), ParseError("bad line 3")):
            def fail(self, *args, _error=error, **kwargs):
                raise _error

            monkeypatch.setattr(cls, "sents", fail)
            message = self._message(ValueError, self._args("DownloadingReader"))
            assert message == f"The DownloadingReader reader failed ({type(error).__name__}: {error})"


_CONLLU = """# sent_id = 1
# text = Gallia est omnis divisa in partes tres.
1	Gallia	Gallia	PROPN	_	_	4	nsubj	_	_
2	est	sum	AUX	_	_	4	aux	_	_
3	omnis	omnis	ADJ	_	_	1	amod	_	_
4	divisa	divido	VERB	_	_	0	root	_	_
5	in	in	ADP	_	_	7	case	_	_
6	partes	pars	NOUN	_	_	7	nummod	_	_
7	tres	tres	NUM	_	_	4	obl	_	SpaceAfter=No
8	.	.	PUNCT	_	_	4	punct	_	_

# sent_id = 2
# text = Veni.
1	Veni	venio	VERB	_	_	0	root	_	SpaceAfter=No
2	.	.	PUNCT	_	_	1	punct	_	_

"""


class TestRealReaders:
    """latincy-readers itself, where installed."""

    def test_ud_reader_gives_the_text_lines(self, tmp_path):
        pytest.importorskip("latincyreaders")
        (tmp_path / "la_perseus-ud-test.conllu").write_text(_CONLLU, encoding="utf-8")
        out = sentences_from_reader(open_reader("perseus", root=tmp_path))
        assert [s.text for s in out] == ["Gallia est omnis divisa in partes tres."]
        assert out[0].source == "PerseusUDReader"

    def test_a_folder_of_treebanks_gives_only_the_named_one(self, tmp_path):
        pytest.importorskip("latincyreaders")
        for name, text in (("UD_Latin-Perseus", _CONLLU),
                           ("UD_Latin-ITTB", _CONLLU.replace("Gallia", "Summa"))):
            (tmp_path / name).mkdir()
            (tmp_path / name / "la-ud-test.conllu").write_text(text, encoding="utf-8")
        out = sentences_from_reader(open_reader("perseus", root=tmp_path))
        assert [s.text for s in out] == ["Gallia est omnis divisa in partes tres."]

    def test_a_malformed_treebank_is_a_printable_error(self, tmp_path):
        pytest.importorskip("latincyreaders")
        (tmp_path / "la-ud-test.conllu").write_text("# text = Veni.\n1\tVeni broken\n\n", encoding="utf-8")
        args = Namespace(reader="perseus", reader_root=str(tmp_path), fileids=None, download=False)
        with pytest.raises(ValueError, match="perseus reader failed"):
            reader_sentences(args)

    @pytest.mark.parametrize("name", ["ProjectGutenbergReader", "CombinedReader"])
    def test_readers_the_options_cannot_open(self, name):
        pytest.importorskip("latincyreaders")
        with pytest.raises(ValueError, match="cannot be opened by name"):
            open_reader(name)

    def test_plaintext_reader_splits_without_a_model(self, tmp_path):
        pytest.importorskip("latincyreaders")
        (tmp_path / "bg.txt").write_text(
            "Gallia est omnis divisa in partes tres. Quarum unam incolunt Belgae, aliam Aquitani.",
            encoding="utf-8")
        reader = open_reader("plaintext", root=tmp_path)
        assert [s.text for s in sentences_from_reader(reader)] == [
            "Gallia est omnis divisa in partes tres.",
            "Quarum unam incolunt Belgae, aliam Aquitani.",
        ]


class TestSplitSentences:
    def test_punctuation_and_paragraphs(self):
        pytest.importorskip("spacy")
        from latincy_learn.data.corpus import split_sentences

        text = ("Gallia est omnis divisa\nin partes tres. Veni.\n\n"
                "Quarum unam incolunt Belgae, aliam Aquitani")
        assert [s.text for s in split_sentences(text, source="bg.txt")] == [
            "Gallia est omnis divisa in partes tres.",
            "Quarum unam incolunt Belgae, aliam Aquitani",
        ]

    @pytest.mark.parametrize("blank", ["\n\n", "\n \n", "\n\t \n", "\r\n\r\n"])
    def test_a_heading_is_not_joined_to_the_next_sentence(self, blank):
        pytest.importorskip("spacy")
        from latincy_learn.data.corpus import split_sentences

        text = f"LIBER PRIMVS{blank}Gallia est omnis divisa in partes tres."
        assert [s.text for s in split_sentences(text)] == ["Gallia est omnis divisa in partes tres."]

    @pytest.mark.parametrize("abbreviation", ["App.", "Cn.", "Q.", "Ser.", "Sp.", "Ti.", "Tib.", "pr."])
    def test_an_abbreviation_does_not_end_the_sentence(self, abbreviation):
        pytest.importorskip("spacy")
        from latincy_learn.data.corpus import split_sentences

        text = f"Eo anno consules fuerunt {abbreviation} Postumius et Q. Marcius Philippus viri clari."
        assert [s.text for s in split_sentences(text)] == [text]
