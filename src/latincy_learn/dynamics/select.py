"""Selection: the next cards for a learner, from a bank.

Due keys first (most overdue first), then keys the learner has not met, then
whatever is left; no type takes more than its cap, and two cards of one type
do not sit side by side when an order without that exists.
"""
from __future__ import annotations

import random
from typing import Any, Sequence

from latincy_learn.dynamics.components import components
from latincy_learn.dynamics.schedule import DAY, LearnerModel


def select(items: Sequence[dict[str, Any]], model: LearnerModel, n: int, now: float,
           max_per_type: int | None = None, rng: random.Random | None = None) -> list[dict[str, Any]]:
    rng = rng or random.Random()
    due = {s.key: (now - s.due) / DAY for s in model.due(now)}

    def score(item: dict[str, Any]) -> tuple[float, int, float]:
        keys = [k for k in components(item) if model.tracks(k)]
        overdue = sum(1.0 + due[k] for k in keys if k in due)
        fresh = sum(1 for k in keys if model.is_new(k))
        return (overdue, fresh, rng.random())           # the last term only breaks ties

    ranked = sorted(items, key=score, reverse=True)
    chosen: list[dict[str, Any]] = []
    per_type: dict[str, int] = {}
    for item in ranked:
        kind = str(item.get("type", ""))
        if max_per_type is not None and per_type.get(kind, 0) >= max_per_type:
            continue
        chosen.append(item)
        per_type[kind] = per_type.get(kind, 0) + 1
        if len(chosen) == n:
            break
    return _interleave(chosen)


def _interleave(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the ranking, but put no two cards of one type side by side when an order without that exists.

    The next card is the best-ranked one of another type than the last —
    unless some type now makes up more than half of what is left: then it
    has to go next, or two of it will meet later.
    """
    out: list[dict[str, Any]] = []
    waiting = list(items)
    while waiting:
        last = out[-1].get("type") if out else None
        counts: dict[Any, int] = {}
        for item in waiting:
            counts[item.get("type")] = counts.get(item.get("type"), 0) + 1
        crowded = [t for t, c in counts.items() if c > len(waiting) // 2 and (not out or t != last)]
        if crowded:
            pick = next(i for i, item in enumerate(waiting) if item.get("type") == crowded[0])
        else:
            pick = next((i for i, item in enumerate(waiting) if not out or item.get("type") != last), 0)
        out.append(waiting.pop(pick))
    return out
