"""Tests for latincy_learn core framework — mocks only, no LatinCy needed."""
from __future__ import annotations

import json

import pytest

from latincy_learn.base import (
    ErrorType,
    Exercise,
    ExerciseResult,
    InteractionRecord,
    Lesson,
)
from latincy_learn.data.corpus import (
    SAMPLE_SENTENCES,
    Sentence,
    load_sample_sentences,
    load_sentences,
)
from latincy_learn.exercises.cloze import ClozeExercise
from latincy_learn.exercises.column_match import STARTER_LEXICON, ColumnMatchExercise
from latincy_learn.exercises.double_cloze import DoubleClozeExercise
from latincy_learn.exercises.free_response_cloze import FreeResponseClozeExercise
from latincy_learn.logging.logger import InteractionLogger
from tests.conftest import make_mock_nlp


# ── ErrorType ──────────────────────────────────────────────────────────────


class TestErrorType:
    def test_error_type_values(self):
        assert ErrorType.CORRECT.value == "correct"
        assert ErrorType.WRONG_CASE.value == "wrong_case"
        assert ErrorType.SEMANTICALLY_CLOSE.value == "semantically_close"

    def test_all_error_types_exist(self):
        expected = {
            "CORRECT", "WRONG_CASE", "WRONG_NUMBER", "WRONG_TENSE",
            "WRONG_MOOD", "WRONG_VOICE", "WRONG_PERSON", "WRONG_GENDER",
            "WRONG_DEGREE", "SEMANTICALLY_CLOSE", "WRONG_LEMMA_SAME_POS",
            "WRONG_LEMMA_DIFF_POS", "UNKNOWN",
        }
        actual = {e.name for e in ErrorType}
        assert expected == actual


# ── ExerciseResult ─────────────────────────────────────────────────────────


class TestExerciseResult:
    def test_create_correct_result(self):
        result = ExerciseResult(
            correct=True, expected="aquam", received="aquam",
        )
        assert result.correct is True
        assert result.error_type == ErrorType.UNKNOWN

    def test_create_error_result(self):
        result = ExerciseResult(
            correct=False, expected="aquam", received="aqua",
            error_type=ErrorType.WRONG_CASE,
            detail={"target_case": "Acc", "answer_case": "Nom"},
        )
        assert not result.correct
        assert result.error_type == ErrorType.WRONG_CASE
        assert result.detail["target_case"] == "Acc"


# ── InteractionRecord ─────────────────────────────────────────────────────


class TestInteractionRecord:
    def test_create_record(self):
        record = InteractionRecord(
            session_id="s1", exercise_type="ClozeExercise",
            expected="aquam", received="aquam", correct=True,
        )
        assert record.session_id == "s1"
        assert record.record_id  # auto-generated UUID
        assert record.timestamp > 0


# ── Exercise ABC ───────────────────────────────────────────────────────────


class TestExerciseABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            Exercise()


# ── Corpus ─────────────────────────────────────────────────────────────────


class TestCorpus:
    def test_sample_sentences_count(self):
        assert len(SAMPLE_SENTENCES) == 15

    def test_load_sample_sentences(self):
        sentences = load_sample_sentences()
        assert len(sentences) == 15
        assert all(isinstance(s, Sentence) for s in sentences)
        assert sentences[0].source == "built-in"

    def test_load_sentences(self):
        texts = ["Veni.", "Vidi.", "Vici."]
        sentences = load_sentences(texts, source="test")
        assert len(sentences) == 3
        assert sentences[0].text == "Veni."
        assert sentences[0].source == "test"


# ── ClozeExercise ─────────────────────────────────────────────────────────


class TestClozeExercise:
    def test_lifecycle(self):
        nlp = make_mock_nlp()
        ex = ClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            distractors=["Roma", "Italia", "Hispania"],
        )

        presentation = ex.present()
        assert presentation["type"] == "cloze_mc"
        assert "______" in presentation["sentence"]
        assert len(presentation["options"]) == 4

        result = ex.evaluate("Gallia")
        assert result.correct is True
        assert result.error_type == ErrorType.CORRECT

    def test_wrong_answer(self):
        nlp = make_mock_nlp()
        ex = ClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            distractors=["Roma", "Italia"],
        )
        result = ex.evaluate("Roma")
        assert result.correct is False

    def test_not_prepared_raises(self):
        ex = ClozeExercise()
        with pytest.raises(RuntimeError, match="not prepared"):
            ex.present()


# ── DoubleClozeExercise ───────────────────────────────────────────────────


class TestDoubleClozeExercise:
    def test_lifecycle(self):
        nlp = make_mock_nlp()
        ex = DoubleClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_indices=(0, 2),
            options_a=["Gallia", "Roma"],
            options_b=["omnis", "omnes"],
            contrast_feature="Case",
        )

        presentation = ex.present()
        assert presentation["type"] == "double_cloze"
        assert "___A___" in presentation["sentence"]
        assert "___B___" in presentation["sentence"]

        result = ex.evaluate("Gallia|omnis")
        assert result.correct is True

    def test_wrong_answer(self):
        nlp = make_mock_nlp()
        ex = DoubleClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_indices=(0, 2),
            options_a=["Gallia", "Roma"],
            options_b=["omnis", "omnes"],
            contrast_feature="Case",
        )
        result = ex.evaluate("Roma|omnes")
        assert not result.correct
        assert result.error_type == ErrorType.WRONG_CASE


# ── ColumnMatchExercise ───────────────────────────────────────────────────


class TestColumnMatchExercise:
    def test_lifecycle(self):
        ex = ColumnMatchExercise()
        ex.prepare(num_pairs=3, word_list=["aqua", "terra", "ignis"])

        presentation = ex.present()
        assert presentation["type"] == "column_match"
        assert len(presentation["l2_column"]) == 3
        assert len(presentation["l1_column"]) == 3

        answer = "aqua:water,terra:earth,ignis:fire"
        result = ex.evaluate(answer)
        assert result.correct is True

    def test_glosses_with_commas_and_colons(self):
        """Lexicon glosses hold commas ("faithful, loyal"): a right match is right."""
        lexicon = {"fidum": "faithful, loyal", "iter": "journey", "gratias": "thanks (w/agere: give thanks)",
                   "artes": "skill/craft/art"}
        ex = ColumnMatchExercise(lexicon=lexicon)
        ex.prepare(num_pairs=4)
        answer = ",".join(f"{form}:{gloss}" for form, gloss in lexicon.items())
        result = ex.evaluate(answer)
        assert result.correct is True and result.detail["correct_count"] == 4
        swapped = "fidum:journey,iter:faithful, loyal,gratias:thanks (w/agere: give thanks),artes:skill/craft/art"
        assert ex.evaluate(swapped).detail["correct_count"] == 2

    def test_partial_correct(self):
        ex = ColumnMatchExercise()
        ex.prepare(num_pairs=3, word_list=["aqua", "terra", "ignis"])

        result = ex.evaluate("aqua:water,terra:fire,ignis:earth")
        assert not result.correct
        assert result.detail["correct_count"] == 1

    def test_starter_lexicon_size(self):
        assert len(STARTER_LEXICON) == 36


# ── FreeResponseClozeExercise ─────────────────────────────────────────────


class TestFreeResponseClozeExercise:
    def test_correct_answer(self):
        nlp = make_mock_nlp()
        ex = FreeResponseClozeExercise(nlp=nlp)
        ex.prepare(sentence="Gallia est omnis divisa", target_idx=0)

        presentation = ex.present()
        assert presentation["type"] == "free_response_cloze"
        assert "______" in presentation["sentence"]

        result = ex.evaluate("Gallia")
        assert result.correct is True

    def test_wrong_answer_has_feedback(self):
        nlp = make_mock_nlp()
        ex = FreeResponseClozeExercise(nlp=nlp)
        ex.prepare(sentence="Gallia est omnis divisa", target_idx=0)

        result = ex.evaluate("Roma")
        assert not result.correct

        fb = ex.feedback()
        assert fb["correct"] is False
        assert "Gallia" in fb["message"]


# ── Lesson ─────────────────────────────────────────────────────────────────


class TestLesson:
    def test_lesson_run(self):
        nlp = make_mock_nlp()
        ex1 = ClozeExercise(nlp=nlp)
        ex1.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            distractors=["Roma"],
        )

        ex2 = ColumnMatchExercise()
        ex2.prepare(num_pairs=2, word_list=["aqua", "terra"])

        lesson = Lesson(exercises=[ex1, ex2])
        records = lesson.run_all(["Gallia", "aqua:water,terra:earth"])

        assert len(records) == 2
        assert lesson.score["total"] == 2
        assert lesson.score["correct"] == 2
        assert lesson.score["accuracy"] == 1.0

    def test_lesson_wrong_answer_count(self):
        nlp = make_mock_nlp()
        lesson = Lesson()

        ex = ClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            distractors=["Roma"],
        )
        lesson.add_exercise(ex)

        lesson.run_all(["Roma"])
        assert lesson.score["correct"] == 0
        assert lesson.score["accuracy"] == 0.0


# ── InteractionLogger ─────────────────────────────────────────────────────


class TestInteractionLogger:
    def test_log_and_stats(self):
        logger = InteractionLogger(session_id="test")

        r1 = InteractionRecord(correct=True, error_type=ErrorType.CORRECT)
        r2 = InteractionRecord(correct=False, error_type=ErrorType.WRONG_CASE)
        r3 = InteractionRecord(correct=False, error_type=ErrorType.WRONG_CASE)

        logger.log_many([r1, r2, r3])

        stats = logger.stats
        assert stats["total"] == 3
        assert stats["correct"] == 1
        assert stats["error_distribution"]["wrong_case"] == 2

    def test_json_export(self):
        logger = InteractionLogger()
        logger.log(InteractionRecord(correct=True, error_type=ErrorType.CORRECT))

        data = json.loads(logger.to_json())
        assert len(data) == 1
        assert data[0]["correct"] is True

    def test_csv_export(self):
        logger = InteractionLogger()
        logger.log(InteractionRecord(
            correct=True,
            error_type=ErrorType.CORRECT,
            expected="aquam",
            received="aquam",
        ))

        csv_str = logger.to_csv()
        assert "record_id" in csv_str
        assert "aquam" in csv_str

    def test_empty_stats(self):
        logger = InteractionLogger()
        stats = logger.stats
        assert stats["total"] == 0
        assert stats["accuracy"] == 0.0
