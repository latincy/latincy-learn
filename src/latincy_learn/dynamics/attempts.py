"""Attempts: one learner event, whichever log it came from.

The package writes three records of the same thing — the drill engine's
browser log (``t, source, bank, id, stem, type, clean, mistakes, ms, report, text, v``), the Python
:class:`~latincy_learn.base.InteractionRecord`, and the API's rows. An
:class:`Attempt` is the one shape the rest of this subpackage reads.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from latincy_learn.dynamics.components import components


@dataclass(frozen=True)
class Attempt:
    item_id: str
    type: str = ""
    correct: bool = False            # right with no mistake on the way ("clean")
    mistakes: int = 0
    ms: float = 0.0
    at: float = 0.0                  # epoch seconds
    learner: str = ""
    source: str = ""                 # the bank / text the card came from
    stem: str = ""                   # the exercise the card was drawn from (bank.stem_id)
    error: str = ""                  # an ErrorType value, when the log has one
    components: tuple[str, ...] = ()

    @property
    def grade(self) -> int:
        """0–5, the scale schedulers read: 5 clean, 3 one mistake, then 2, 1."""
        if self.correct and not self.mistakes:
            return 5
        return {0: 1, 1: 3, 2: 2}.get(self.mistakes, 1)

    @classmethod
    def from_engine_row(cls, row: Mapping[str, Any], bank: Mapping[str, dict] | None = None,
                        learner: str = "") -> "Attempt":
        """A drill-engine log row. ``bank`` (``{item id: item}``) supplies the components."""
        item = (bank or {}).get(str(row.get("id", "")), {})
        clean = row.get("clean")
        if isinstance(clean, str):
            clean = clean.strip().lower() in ("true", "1")
        return cls(
            item_id=str(row.get("id", "")), type=str(row.get("type", "") or item.get("type", "")),
            correct=bool(clean), mistakes=int(float(row.get("mistakes") or 0)), ms=float(row.get("ms") or 0),
            at=_epoch(row.get("t")), learner=learner, source=str(row.get("source", "") or ""),
            stem=str(row.get("stem", "") or item.get("stem", "") or ""),
            components=components(item) if item else (),
        )

    @classmethod
    def from_record(cls, record: Any, item: dict | None = None) -> "Attempt":
        """A Python ``InteractionRecord`` (a single answer: right or wrong)."""
        error = getattr(getattr(record, "error_type", None), "value", "") or ""
        return cls(
            item_id=str(getattr(record, "record_id", "")), type=str(getattr(record, "exercise_type", "")),
            correct=bool(record.correct), mistakes=0 if record.correct else 1,
            ms=float(getattr(record, "response_time_ms", 0) or 0), at=float(getattr(record, "timestamp", 0) or 0),
            learner=str(getattr(record, "session_id", "")), source=str(getattr(record, "lesson_id", "")),
            error="" if error in ("correct", "unknown") else error,
            components=components(item) if item else (),
        )


def _epoch(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return 0.0


def read_engine_csv(text: str, bank: Mapping[str, dict] | None = None, learner: str = "") -> list[Attempt]:
    """Attempts from the CSV the drill engine exports.

    Report rows are not attempts, and an attempt on a card the learner later
    reported does not count: the card was wrong, not the learner. As in the
    engine, a report covers every card of its ``stem``; a row without one is
    known by its ``bank`` and ``id``.
    """
    rows = list(csv.DictReader(io.StringIO(text)))
    reported = {_card_key(r) for r in rows if r.get("report") and (r.get("stem") or r.get("id"))}
    return [Attempt.from_engine_row(row, bank, learner) for row in rows
            if not row.get("report") and _card_key(row) not in reported]


def _card_key(row: Mapping[str, Any]) -> tuple[str, str]:
    stem = row.get("stem") or ""
    return ("stem", stem) if stem else (row.get("bank") or "", row.get("id") or "")


def read_engine_reports(text: str) -> list[dict[str, str]]:
    """The report rows of an engine CSV: source, bank, id, stem, type, report, text, t."""
    keep = ("t", "source", "bank", "id", "stem", "type", "report", "text")
    return [{k: row.get(k) or "" for k in keep} for row in csv.DictReader(io.StringIO(text)) if row.get("report")]
