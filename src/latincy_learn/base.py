"""Abstract exercise framework with NLP-informed error classification."""
from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ErrorType(Enum):
    """NLP-informed error categories for learner response classification."""

    CORRECT = "correct"
    WRONG_CASE = "wrong_case"
    WRONG_NUMBER = "wrong_number"
    WRONG_TENSE = "wrong_tense"
    WRONG_MOOD = "wrong_mood"
    WRONG_VOICE = "wrong_voice"
    WRONG_PERSON = "wrong_person"
    WRONG_GENDER = "wrong_gender"
    WRONG_DEGREE = "wrong_degree"
    SEMANTICALLY_CLOSE = "semantically_close"
    WRONG_LEMMA_SAME_POS = "wrong_lemma_same_pos"
    WRONG_LEMMA_DIFF_POS = "wrong_lemma_diff_pos"
    UNKNOWN = "unknown"


@dataclass
class ExerciseResult:
    """Assessment outcome for a single exercise interaction."""

    correct: bool
    expected: str
    received: str
    error_type: ErrorType = ErrorType.UNKNOWN
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class InteractionRecord:
    """Complete record of a learner interaction for research data."""

    record_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""
    lesson_id: str = ""
    exercise_type: str = ""
    timestamp: float = field(default_factory=time.time)
    prompt: dict[str, Any] = field(default_factory=dict)
    expected: str = ""
    received: str = ""
    correct: bool = False
    error_type: ErrorType = ErrorType.UNKNOWN
    morph_detail: dict[str, Any] = field(default_factory=dict)
    response_time_ms: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)


class Exercise(ABC):
    """Abstract base enforcing PREPARE -> PRESENT -> EVALUATE -> FEEDBACK -> RECORD."""

    #: Annotation layers this exercise type is a projection of. Names follow
    #: the latincy-viewer substrate (``morph``, ``lemma``, ``gloss``, ``syntax``,
    #: ``entity``, ...) plus learn-only pseudo-layers (``vectors``, ``ppmi``,
    #: ``parallel``). "Can type X be generated from this input?" is then a
    #: set-containment query — see ``generation.available_types``.
    REQUIRED_LAYERS: frozenset[str] = frozenset()

    #: Indices into the card's ``tokens`` list (and its ``source`` list) of
    #: the tokens written onto the one before them: split enclitics (*que*,
    #: *ne*, *ue*). The serializer writes them as ``display.glue`` /
    #: ``display.source_glue`` when there are any.
    glue: tuple[int, ...] = ()
    source_glue: tuple[int, ...] = ()

    def __init__(
        self,
        nlp: Any = None,
        session_id: str = "",
        lesson_id: str = "",
    ) -> None:
        self.nlp = nlp
        self.session_id = session_id
        self.lesson_id = lesson_id
        self._prepared: bool = False
        self._result: Optional[ExerciseResult] = None
        self._present_time: float = 0.0

    @abstractmethod
    def prepare(self, **kwargs: Any) -> None:
        """Set up exercise from NLP data. Must set self._prepared = True."""
        ...

    @abstractmethod
    def present(self) -> dict[str, Any]:
        """Return presentation dict. Requires prepare() first."""
        ...

    @abstractmethod
    def evaluate(self, answer: str) -> ExerciseResult:
        """Assess learner answer with error classification."""
        ...

    @abstractmethod
    def feedback(self) -> dict[str, Any]:
        """Return feedback dict. Requires evaluate() first."""
        ...

    def run(self, answer: str) -> InteractionRecord:
        """Execute full lifecycle: present -> evaluate -> feedback -> record."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        presentation = self.present()
        self._present_time = time.time()

        self._result = self.evaluate(answer)
        response_time = (time.time() - self._present_time) * 1000

        fb = self.feedback()

        return InteractionRecord(
            session_id=self.session_id,
            lesson_id=self.lesson_id,
            exercise_type=self.__class__.__name__,
            prompt=presentation,
            expected=self._result.expected,
            received=self._result.received,
            correct=self._result.correct,
            error_type=self._result.error_type,
            morph_detail=self._result.detail,
            response_time_ms=response_time,
            detail={"feedback": fb},
        )


class Lesson:
    """Composable sequence of exercises with session tracking and scoring."""

    def __init__(
        self,
        exercises: list[Exercise] | None = None,
        session_id: str = "",
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.lesson_id = str(uuid.uuid4())
        self.exercises: list[Exercise] = []
        self.records: list[InteractionRecord] = []

        if exercises:
            for ex in exercises:
                self.add_exercise(ex)

    def add_exercise(self, exercise: Exercise) -> None:
        """Add an exercise and bind session/lesson IDs."""
        exercise.session_id = self.session_id
        exercise.lesson_id = self.lesson_id
        self.exercises.append(exercise)

    def run_all(self, answers: list[str]) -> list[InteractionRecord]:
        """Run all exercises with provided answers."""
        if len(answers) != len(self.exercises):
            raise ValueError(
                f"Expected {len(self.exercises)} answers, got {len(answers)}"
            )
        self.records = []
        for exercise, answer in zip(self.exercises, answers):
            record = exercise.run(answer)
            self.records.append(record)
        return self.records

    @property
    def score(self) -> dict[str, Any]:
        """Aggregate score for completed exercises."""
        if not self.records:
            return {"total": 0, "correct": 0, "accuracy": 0.0}
        correct = sum(1 for r in self.records if r.correct)
        total = len(self.records)
        return {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total > 0 else 0.0,
        }
