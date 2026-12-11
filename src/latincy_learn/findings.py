"""Consistency-check skips as findings: opt-in, for latincy-feedback.

The factories skip a token when its tags contradict the syntax or the
lexicon (a subject not in the nominative, an adjective that disagrees with
its noun, a form the lexicon does not generate in its tagged cell). Each
such skip is a finding about the model or the lexicon, not about this
package. Nothing is recorded unless a sink is set::

    from latincy_learn import findings
    with findings.to_jsonl("findings.jsonl"):
        exercises_from_doc(doc, ...)

Every finding also goes to the ``latincy_learn.findings`` logger at DEBUG
level while a sink is active. The record shape is provisional (the
latincy-feedback findings inbox has not named its fields yet): ``project``,
``version``, ``date``, ``kind``, ``check``, ``sentence``, ``index``,
``token``, ``lemma``, ``upos``, ``feats``, ``observed``.
"""
from __future__ import annotations

import contextlib
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger("latincy_learn.findings")

_sink: Callable[[dict[str, Any]], None] | None = None


def active() -> bool:
    """Is a sink listening? (Factories check before building a record.)"""
    return _sink is not None


def set_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    """Send each finding to ``sink`` (a callable taking the record), or stop (None)."""
    global _sink
    _sink = sink


@contextlib.contextmanager
def collect() -> Iterator[list[dict[str, Any]]]:
    """Findings recorded inside the block, as a list (one per check, sentence and token)."""
    out: list[dict[str, Any]] = []
    seen: set[tuple] = set()

    def keep(record: dict[str, Any]) -> None:
        key = (record["check"], record["sentence"], record["index"])
        if key not in seen:
            seen.add(key)
            out.append(record)

    previous = _sink
    set_sink(keep)
    try:
        yield out
    finally:
        set_sink(previous)


@contextlib.contextmanager
def to_jsonl(path: str | Path) -> Iterator[list[dict[str, Any]]]:
    """As :func:`collect`, and append the findings to ``path`` (JSON Lines) at the end."""
    with collect() as out:
        yield out
    if out:
        with Path(path).open("a", encoding="utf-8") as fh:
            for record in out:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("latincy-learn")
    except Exception:
        return ""


def record(token: Any, kind: str, check: str, observed: Any = None) -> None:
    """Record a skip on ``token``: ``kind`` is what looks wrong (``feats``,
    ``lemma``, ...), ``check`` the test that fired, ``observed`` what it saw."""
    if _sink is None:
        return
    from latincy_learn import display, syntax

    doc = getattr(token, "doc", None)
    try:
        sentence = display.sentence_text(doc) if doc is not None else ""
    except Exception:
        sentence = ""
    rec = {
        "project": "latincy-learn",
        "version": _version(),
        "date": date.today().isoformat(),
        "kind": kind,
        "check": check,
        "sentence": sentence,
        "index": getattr(token, "i", None),
        "token": display.surface(token),
        "lemma": str(getattr(token, "lemma_", "") or ""),
        "upos": str(getattr(token, "pos_", "") or ""),
        "feats": syntax.feats(token),
        "observed": observed,
    }
    logger.debug("%s", rec)
    try:
        _sink(rec)
    except Exception:
        logger.exception("findings sink failed")
