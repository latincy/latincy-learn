"""Organizing and tracking: what a card exercises, what a learner did, what is due.

Generation makes cards; this subpackage is what a deployment needs around
them. It is stdlib-only, holds no storage engine and draws no interface:
everything is plain data in, plain data out, so a static page, the API or a
notebook can each keep the state wherever suits it.

- :mod:`components` — the keys learning is tracked against (a lemma, a
  feature value, a relation), derived from a bank item
- :mod:`attempts`   — one learner event, read from any of the package's logs
- :mod:`schedule`   — memory state per key and the schedulers that move it
  (:class:`Leitner`, :class:`SM2`), gathered in a :class:`LearnerModel`
- :mod:`select`     — the next cards for a learner, from a bank
- :mod:`metrics`    — how a bank is distributed; how a learner is doing
"""
from latincy_learn.dynamics.attempts import Attempt, read_engine_csv, read_engine_reports
from latincy_learn.dynamics.components import components, kind_of, stamp
from latincy_learn.dynamics.metrics import bank_distribution, coverage, passage_components, performance
from latincy_learn.dynamics.schedule import SM2, LearnerModel, Leitner, MemoryState, Scheduler
from latincy_learn.dynamics.select import select

__all__ = [
    "Attempt", "read_engine_csv", "read_engine_reports", "components", "kind_of", "stamp",
    "bank_distribution", "coverage", "passage_components", "performance",
    "SM2", "LearnerModel", "Leitner", "MemoryState", "Scheduler", "select",
]
