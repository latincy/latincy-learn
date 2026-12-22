"""Session-level interaction logger with multi-format export."""
from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from latincy_learn.base import InteractionRecord


class InteractionLogger:
    """Logs and exports interaction records for research analysis."""

    def __init__(self, session_id: str = "") -> None:
        self.session_id = session_id
        self.records: list[InteractionRecord] = []

    def log(self, record: InteractionRecord) -> None:
        """Add an interaction record."""
        self.records.append(record)

    def log_many(self, records: list[InteractionRecord]) -> None:
        """Add multiple interaction records."""
        self.records.extend(records)

    @property
    def stats(self) -> dict[str, Any]:
        """Accuracy and error distribution statistics."""
        if not self.records:
            return {
                "total": 0,
                "correct": 0,
                "accuracy": 0.0,
                "error_distribution": {},
            }

        total = len(self.records)
        correct = sum(1 for r in self.records if r.correct)

        error_counts: dict[str, int] = {}
        for r in self.records:
            if not r.correct:
                key = r.error_type.value
                error_counts[key] = error_counts.get(key, 0) + 1

        return {
            "total": total,
            "correct": correct,
            "accuracy": correct / total,
            "error_distribution": error_counts,
        }

    def _record_to_dict(self, record: InteractionRecord) -> dict[str, Any]:
        d = asdict(record)
        d["error_type"] = record.error_type.value
        return d

    def to_json(self, indent: int = 2) -> str:
        """Export all records as JSON string."""
        return json.dumps(
            [self._record_to_dict(r) for r in self.records],
            indent=indent,
            default=str,
        )

    def to_jsonl(self) -> str:
        """Export all records as JSONL (one JSON object per line)."""
        return "\n".join(
            json.dumps(self._record_to_dict(r), default=str)
            for r in self.records
        )

    def to_csv(self) -> str:
        """Export records as CSV string."""
        if not self.records:
            return ""

        fieldnames = [
            "record_id", "session_id", "lesson_id", "exercise_type",
            "timestamp", "expected", "received", "correct",
            "error_type", "response_time_ms",
        ]

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        for record in self.records:
            writer.writerow({
                "record_id": record.record_id,
                "session_id": record.session_id,
                "lesson_id": record.lesson_id,
                "exercise_type": record.exercise_type,
                "timestamp": record.timestamp,
                "expected": record.expected,
                "received": record.received,
                "correct": record.correct,
                "error_type": record.error_type.value,
                "response_time_ms": record.response_time_ms,
            })

        return output.getvalue()

    def export_json(self, path: str) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def export_jsonl(self, path: str) -> None:
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")

    def export_csv(self, path: str) -> None:
        Path(path).write_text(self.to_csv(), encoding="utf-8")
