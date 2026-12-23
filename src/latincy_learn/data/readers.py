"""Sentences from latincy-readers corpus readers.

latincy-learn reads no corpus format itself: a UD treebank, a Tesserae text, a Latin Library
file or any other collection reaches it through a latincy-readers reader, which owns the
format, the download and the credit. Only sentence text is taken; every annotation
the exercises use comes from the LatinCy pipeline that learn runs on that text.

Needs the ``[readers]`` extra (latincy-readers) only to open a reader by name; any object
with a ``sents(fileids=..., as_text=True)`` method works with :func:`sentences_from_reader`.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from latincy_learn.data.corpus import Sentence

DEFAULT_READER = "perseus"
READERS_HINT = "Corpus readers need latincy-readers: pip install 'latincy-learn[readers]'"

# Short names for the CLI; any reader class latincyreaders exports works by its class name too.
READER_ALIASES: dict[str, str] = {
    "perseus": "PerseusUDReader",
    "proiel": "PROIELReader",
    "ittb": "ITTBReader",
    "llct": "LLCTReader",
    "udante": "UDanteReader",
    "circse": "CIRCSEReader",
    "tesserae": "TesseraeReader",
    "latinlibrary": "LatinLibraryReader",
    "plaintext": "PlaintextReader",
}


def open_reader(
    name: str,
    root: str | Path | None = None,
    fileids: str | None = None,
    download: bool = False,
) -> Any:
    """A latincy-readers reader by short name (``perseus``) or class name (``CSELReader``).

    The reader splits documents with its MINIMAL level (blank model, rule-based
    sentencizer), so no second LatinCy model is loaded. With ``download`` False a
    reader that can fetch its corpus looks only where it is told (``root``, its
    environment variable, ``~/latincy_data``) and makes no network call.

    Raises:
        ImportError: latincy-readers is not installed.
        ValueError: no reader by that name, or one that needs more than these options.
        FileNotFoundError: the corpus is not where the reader looks, or ``root`` holds
            other treebanks but not this reader's.
    """
    try:
        import latincyreaders
    except ImportError as e:
        raise ImportError(READERS_HINT) from e

    cls_name = READER_ALIASES.get(name.lower(), name)
    cls = getattr(latincyreaders, cls_name, None)
    if not (inspect.isclass(cls) and cls_name.endswith("Reader") and hasattr(cls, "sents")):
        raise ValueError(
            f"Unknown reader '{name}'. Short names: {', '.join(READER_ALIASES)}; "
            "or a latincyreaders class name (e.g. CSELReader)."
        )

    params = inspect.signature(cls.__init__).parameters
    needs = [
        name for name, p in list(params.items())[1:]     # [1:]: self
        if name != "root" and p.default is inspect.Parameter.empty
        and p.kind is not inspect.Parameter.VAR_KEYWORD
    ]
    if needs:
        raise ValueError(
            f"{cls_name} cannot be opened by name: it needs {', '.join(needs)}. "
            "Open it in Python and pass it to latincy_learn.sentences_from_reader."
        )
    # Passed through **kwargs by many readers: without it the base reader would default to FULL
    # and load a second LatinCy model just to split sentences.
    open_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if "annotation_level" in params or open_kwargs:
        kwargs["annotation_level"] = latincyreaders.AnnotationLevel.MINIMAL
    if "auto_download" in params:
        kwargs["auto_download"] = download
    if fileids is not None:
        if "fileids" not in params:
            raise ValueError(f"{cls_name} does not select files (--fileids)")
        kwargs["fileids"] = fileids
    if root is not None:
        if "root" not in params:
            raise ValueError(f"{cls_name} does not take a corpus directory (--reader-root)")
        if not Path(root).is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {root}")
        kwargs["root"] = str(_treebank_root(cls, Path(root)))
    elif "root" in params and "auto_download" not in params:
        raise FileNotFoundError(f"{cls_name} reads a local corpus: pass its directory (--reader-root DIR)")
    return cls(**kwargs)


def _treebank_root(cls: Any, root: Path) -> Path:
    """The reader's own treebank under ``root``, where ``root`` is a folder of UD treebanks.

    A UD reader takes every ``.conllu`` file below its root, so given the parent folder it
    would read the neighboring treebanks as its own.
    """
    repo = str(getattr(cls, "CORPUS_URL", "")).rsplit("/", 1)[-1].removesuffix(".git")
    if not repo.startswith("UD_"):
        return root

    def key(name: str) -> str:             # UD_Latin-Perseus, or ud_latin_perseus in ~/latincy_data
        return name.lower().replace("-", "_")

    treebanks = {key(d.name): d for d in root.iterdir() if d.is_dir() and key(d.name).startswith("ud_")}
    if not treebanks:
        return root
    own = key(repo)
    if own in treebanks:
        return treebanks[own]
    # A suffixed copy: UD_Latin-Perseus-master (GitHub zip), UD_Latin-Perseus-r2.15.
    suffixed = sorted((d for k, d in treebanks.items() if k.startswith(own + "_")), key=lambda d: d.name)
    if len(suffixed) == 1:
        return suffixed[0]
    found = ", ".join(sorted(d.name for d in treebanks.values()))
    if suffixed:
        raise FileNotFoundError(f"More than one {repo} in {root} ({found}): point --reader-root at the one to read")
    raise FileNotFoundError(f"No {repo} in {root} (found {found})")


def sentences_from_reader(
    reader: Any,
    fileids: str | list[str] | None = None,
    min_tokens: int = 4,
    max_tokens: int = 25,
) -> list[Sentence]:
    """The reader's sentences as plain text, kept by whitespace-token length.

    Args:
        reader: A latincy-readers reader (or anything with ``sents(fileids=, as_text=True)``).
        fileids: Files to read, or None for all the reader selects.
        min_tokens: Shortest sentence kept.
        max_tokens: Longest sentence kept.
    """
    source = type(reader).__name__
    # Not every reader's sents() selects files (LatinUDReader takes treebanks): ask only those that do.
    if "fileids" in inspect.signature(reader.sents).parameters:
        texts = reader.sents(fileids=fileids, as_text=True)
    elif fileids is not None:
        raise ValueError(f"{source} does not select files (fileids)")
    else:
        texts = reader.sents(as_text=True)
    out: list[Sentence] = []
    for text in texts:
        text = " ".join(str(text).split())
        if min_tokens <= len(text.split()) <= max_tokens:
            out.append(Sentence(text=text, source=source))
    return out


# -- CLI ---------------------------------------------------------------------------------------


def add_reader_arguments(parser: Any) -> None:
    """The corpus-reader options shared by the quiz and bank CLIs."""
    parser.add_argument(
        "--reader", default=None, metavar="NAME",
        help=f"latincy-readers corpus to draw sentences from (default: {DEFAULT_READER}, the UD Perseus "
             f"treebank). Short names: {', '.join(READER_ALIASES)}; or any latincyreaders "
             "class name. Needs the [readers] extra.",
    )
    parser.add_argument(
        "--reader-root", metavar="DIR", default=None,
        help="The corpus's local directory (default: where the reader looks: its environment "
             "variable, then ~/latincy_data)",
    )
    parser.add_argument("--fileids", metavar="GLOB", default=None,
                        help="Only the corpus files matching GLOB")
    parser.add_argument("--download", action="store_true",
                        help="Let the reader fetch its corpus if it is not found (network)")


def resolve_reader_options(parser: Any, args: Any) -> None:
    """Refuse reader options beside ``--input`` (one would be ignored), then fill in the default reader."""
    given = [flag for flag, value in (("--reader", args.reader), ("--reader-root", args.reader_root),
                                      ("--fileids", args.fileids), ("--download", args.download or None))
             if value is not None]
    if args.input and given:
        parser.error(f"--input reads a plaintext file: it cannot be combined with {', '.join(given)}")
    if args.reader is None:
        args.reader = DEFAULT_READER


def reader_sentences(args: Any) -> list[Sentence]:
    """Sentences from the reader the CLI options name.

    Raises ImportError, ValueError or OSError with a message fit to print.
    """
    reader = None
    try:
        reader = open_reader(args.reader, root=args.reader_root, fileids=args.fileids,
                             download=args.download)
        return sentences_from_reader(reader)     # some readers look for their files only here
    except FileNotFoundError as e:
        if args.reader_root is not None or "--reader-root" in str(e):
            raise
        takes_root = reader is None or "root" in inspect.signature(type(reader).__init__).parameters
        ways = "--reader-root DIR, or --download to fetch it" if takes_root else "--download to fetch it"
        raise FileNotFoundError(f"{e}\nPass {ways}.") from e
    except (ImportError, ValueError, OSError):
        raise
    except Exception as e:      # git (RuntimeError) and each format's own parse errors
        raise ValueError(f"The {args.reader} reader failed ({type(e).__name__}: {e})") from e
