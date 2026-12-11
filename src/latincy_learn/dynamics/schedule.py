"""Scheduling: a memory state per key, and the rules that move it.

A :class:`Scheduler` is a pure rule — state and a grade in, state out. A
:class:`LearnerModel` holds one state per key for one learner and is plain
JSON, so the caller decides where it is stored. Keys are whatever the caller
tracks: components (the default), item ids, anything hashable as a string.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Protocol

from latincy_learn.dynamics.attempts import Attempt
from latincy_learn.dynamics.components import kind_of

DAY = 86400.0


@dataclass(frozen=True)
class MemoryState:
    key: str
    seen: int = 0            # attempts recorded
    reps: int = 0            # successes in a row
    lapses: int = 0          # failures after at least one success
    box: int = 0             # Leitner box
    ease: float = 2.5        # SM-2 easiness factor
    interval: float = 0.0    # days until due, as last set
    last: float = 0.0        # epoch seconds of the last attempt
    due: float = 0.0         # epoch seconds


class Scheduler(Protocol):
    def update(self, state: MemoryState, grade: int, now: float) -> MemoryState: ...


@dataclass(frozen=True)
class Leitner:
    """Boxes (Leitner 1972): a clean answer moves a key up one box, anything else back to the first."""

    intervals: tuple[float, ...] = (1, 2, 4, 8, 16)   # days, per box
    passing: int = 4

    def update(self, state: MemoryState, grade: int, now: float) -> MemoryState:
        ok = grade >= self.passing
        box = min(state.box + 1, len(self.intervals) - 1) if ok else 0
        interval = self.intervals[box]
        return replace(state, seen=state.seen + 1, reps=state.reps + 1 if ok else 0,
                       lapses=state.lapses + (0 if ok or not state.reps else 1),
                       box=box, interval=interval, last=now, due=now + interval * DAY)


@dataclass(frozen=True)
class SM2:
    """SuperMemo 2 (Woźniak and Gorzelańczyk 1994): intervals 1, 6, then ×ease; ease moves with a
    passing grade (3–5) and is left alone on a failed one (never below ``min_ease``)."""

    min_ease: float = 1.3

    def update(self, state: MemoryState, grade: int, now: float) -> MemoryState:
        q = max(0, min(5, grade))
        if q < 3:
            reps, interval, ease = 0, 1.0, max(self.min_ease, state.ease)
        else:
            ease = max(self.min_ease, state.ease + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
            reps = state.reps + 1
            interval = 1.0 if reps == 1 else 6.0 if reps == 2 else round(state.interval * ease, 2)
        return replace(state, seen=state.seen + 1, reps=reps,
                       lapses=state.lapses + (1 if q < 3 and state.reps else 0),
                       ease=round(ease, 4), interval=interval, last=now, due=now + interval * DAY)


#: Component kinds a learner model tracks unless told otherwise. ``type`` is
#: left out: how well someone does "parse" cards is a metric, not a memory.
TRACKED_KINDS: tuple[str, ...] = ("lemma", "form", "feat", "rel", "function", "collocation")
# Shape of LearnerModel.to_dict(); the drill engine writes the same number.
STATE_VERSION = 1


class LearnerModel:
    """One learner's memory states, by key."""

    def __init__(self, scheduler: Scheduler | None = None, kinds: Iterable[str] | None = TRACKED_KINDS,
                 states: dict[str, MemoryState] | None = None) -> None:
        self.scheduler: Scheduler = scheduler or Leitner()
        self.kinds = None if kinds is None else tuple(kinds)   # None: track every key
        self.states: dict[str, MemoryState] = dict(states or {})

    def tracks(self, key: str) -> bool:
        return self.kinds is None or kind_of(key) in self.kinds

    def record(self, attempt: Attempt, keys: Iterable[str] | None = None) -> list[MemoryState]:
        """Move every tracked key the attempt exercised; returns the new states.

        The log says whether the card went cleanly, not which part went
        wrong, so all of a card's keys move together.
        """
        moved = []
        for key in (attempt.components if keys is None else keys):
            if not self.tracks(key):
                continue
            state = self.scheduler.update(self.states.get(key, MemoryState(key)), attempt.grade, attempt.at)
            self.states[key] = state
            moved.append(state)
        return moved

    def record_all(self, attempts: Iterable[Attempt]) -> "LearnerModel":
        for attempt in sorted(attempts, key=lambda a: a.at):
            self.record(attempt)
        return self

    def due(self, now: float) -> list[MemoryState]:
        """States due at ``now``, most overdue first."""
        return sorted((s for s in self.states.values() if s.due <= now), key=lambda s: s.due)

    def is_new(self, key: str) -> bool:
        return self.tracks(key) and key not in self.states

    def to_dict(self) -> dict[str, Any]:
        """``{version, scheduler, kinds, states}``; ``version`` is :data:`STATE_VERSION`."""
        return {"version": STATE_VERSION, "scheduler": type(self.scheduler).__name__, "kinds": self.kinds,
                "states": [asdict(s) for s in self.states.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any], scheduler: Scheduler | None = None) -> "LearnerModel":
        named = {"Leitner": Leitner, "SM2": SM2}.get(str(data.get("scheduler", "")), Leitner)
        states = {s["key"]: MemoryState(**s) for s in data.get("states", [])}
        return cls(scheduler or named(), data.get("kinds", TRACKED_KINDS), states)
