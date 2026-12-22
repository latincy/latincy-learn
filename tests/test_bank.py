"""Tests for exercise bank serialization."""
import json

import pytest

from tests.conftest import make_mock_nlp, make_mock_token
from latincy_learn.exercises.cloze import ClozeExercise
from latincy_learn.exercises.free_response_cloze import FreeResponseClozeExercise
from latincy_learn.exercises.column_match import ColumnMatchExercise
from latincy_learn.exercises.match_madness import MatchMadnessExercise
from latincy_learn.exercises.free_translation import FreeTranslationExercise
from latincy_learn.exercises.semantic_pair_cloze import SemanticPairClozeExercise
from latincy_learn.bank import serialize_exercise


class TestSerializeCloze:
    def test_serialize_mc_cloze(self):
        nlp = make_mock_nlp()
        ex = ClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            distractors=["Roma", "Italia", "Hispania"],
        )

        result = serialize_exercise(ex, exercise_id="mc_cloze_001")

        assert result["id"] == "mc_cloze_001"
        assert result["type"] == "cloze_mc"
        assert "______" in result["display"]["sentence"]
        assert len(result["display"]["options"]) == 4
        assert result["correct_answer"] == "Gallia"
        assert result["correct_index"] == result["display"]["options"].index("Gallia")
        assert "target_lemma" in result["metadata"]
        assert "target_pos" in result["metadata"]
        # Must be JSON-serializable
        json.dumps(result)

    def test_serialize_includes_instruction(self):
        nlp = make_mock_nlp()
        ex = ClozeExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            distractors=["Roma", "Italia", "Hispania"],
        )

        result = serialize_exercise(ex, exercise_id="mc_cloze_002")
        assert "instruction" in result["display"]


class TestSerializeFreeResponse:
    def test_serialize_free_response(self):
        nlp = make_mock_nlp()
        ex = FreeResponseClozeExercise(nlp=nlp)
        ex.prepare(sentence="Gallia est omnis divisa", target_idx=0)

        result = serialize_exercise(ex, exercise_id="free_001")

        assert result["id"] == "free_001"
        assert result["type"] == "free_response_cloze"
        assert "______" in result["display"]["sentence"]
        assert result["correct_answer"] == "Gallia"
        assert "target_lemma" in result["metadata"]
        json.dumps(result)


class TestSerializeColumnMatch:
    def test_serialize_column_match(self):
        lexicon = {"aquam": "water", "terram": "earth", "caelum": "sky", "ignem": "fire"}
        ex = ColumnMatchExercise(lexicon=lexicon)
        ex.prepare(num_pairs=4)

        result = serialize_exercise(ex, exercise_id="match_001")

        assert result["id"] == "match_001"
        assert result["type"] == "column_match"
        assert len(result["display"]["l2_column"]) == 4
        assert len(result["display"]["l1_column"]) == 4
        assert len(result["pairs"]) == 4
        # pairs has correct mappings
        for pair in result["pairs"]:
            assert pair["form"] in lexicon
            assert pair["lemma"] == lexicon[pair["form"]]
        json.dumps(result)


class TestSerializeMatchMadness:
    def test_serialize_match_madness(self):
        lexicon = {"aquam": "water", "terram": "earth", "caelum": "sky", "ignem": "fire"}
        ex = MatchMadnessExercise(lexicon=lexicon, time_limit=30.0)
        ex.prepare(num_pairs=4)

        result = serialize_exercise(ex, exercise_id="madness_001")

        assert result["id"] == "madness_001"
        assert result["type"] == "match_madness"
        assert result["display"]["time_limit"] == 30.0
        assert len(result["pairs"]) == 4
        json.dumps(result)


class TestSerializeSemanticPairCloze:
    def test_serialize_pair_cloze(self):
        ex = SemanticPairClozeExercise()
        ex.prepare(
            sentence="rex aquam bibit in villa",
            target_a_idx=1,
            target_b_idx=2,
            options_a=["aquam", "terram", "ignem", "ventum"],
            options_b=["bibit", "edit", "videt", "audit"],
            ppmi_score=4.5,
        )

        result = serialize_exercise(ex, exercise_id="pair_001")

        assert result["id"] == "pair_001"
        assert result["type"] == "semantic_pair_cloze"
        assert "___A___" in result["display"]["sentence"]
        assert "___B___" in result["display"]["sentence"]
        assert len(result["display"]["options_a"]) == 4
        assert len(result["display"]["options_b"]) == 4
        assert result["correct_answer_a"] == "aquam"
        assert result["correct_answer_b"] == "bibit"
        assert result["metadata"]["ppmi_score"] == 4.5
        json.dumps(result)


class TestSerializeFreeTranslation:
    def test_serialize_free_translation(self):
        nlp = make_mock_nlp()
        ex = FreeTranslationExercise(nlp=nlp)
        ex.prepare(
            sentence="Gallia est omnis divisa",
            target_idx=0,
            glosses=["Gaul", "France"],
            target_lemma="gallia",
        )

        result = serialize_exercise(ex, exercise_id="trans_001")

        assert result["id"] == "trans_001"
        assert result["type"] == "free_translation"
        assert "[" in result["display"]["sentence"]  # gloss inserted
        assert result["correct_answer"] == "Gallia"
        assert result["display"]["glosses"] == ["Gaul", "France"]
        assert result["metadata"]["target_lemma"] == "gallia"
        json.dumps(result)


# -- Plaintext -> bank (the producer path) ------------------------------------


class TestBankFromText:
    def test_builds_bank_from_plaintext(self):
        from latincy_learn.bank import bank_from_text

        nlp = make_mock_nlp()  # multiword -> DEFAULT_TOKENS
        # morph_parse: a type one sentence carries alone (mc_cloze now needs a
        # passage to draw three wrong options from, and makes no card without).
        bank = bank_from_text(
            "Gallia est omnis divisa", nlp=nlp, types=["morph_parse"], count_per_type=1
        )
        assert bank["exercise_count"] == len(bank["exercises"]) >= 1
        assert all(ex["type"] for ex in bank["exercises"])
        # Frozen bank must be JSON-serializable (served with no NLP).
        json.dumps(bank)

    def test_typed_ids(self):
        from latincy_learn.bank import bank_from_text

        nlp = make_mock_nlp()
        bank = bank_from_text(
            "Gallia est omnis divisa", nlp=nlp, types=["morph_parse"], count_per_type=1
        )
        assert bank["exercises"][0]["id"].startswith("morph_parse_")

    def test_empty_text_yields_empty_bank(self):
        from latincy_learn.bank import bank_from_text

        nlp = make_mock_nlp()
        bank = bank_from_text("   ", nlp=nlp)
        assert bank["exercise_count"] == 0
        assert bank["exercises"] == []

    def test_writes_output_file(self, tmp_path):
        from latincy_learn.bank import bank_from_text

        nlp = make_mock_nlp()
        out = tmp_path / "bank.json"
        bank_from_text(
            "Gallia est omnis divisa",
            nlp=nlp,
            types=["morph_parse"],
            count_per_type=1,
            output_path=str(out),
        )
        assert out.exists()
        written = json.loads(out.read_text())
        assert written["exercise_count"] >= 1


class TestContentIds:
    """Ids come from what the card shows and grades, so a rebuild keeps them."""

    @staticmethod
    def _cloze(target_idx=0):
        ex = ClozeExercise(nlp=make_mock_nlp())
        ex.prepare(sentence="Gallia est omnis divisa", target_idx=target_idx,
                   distractors=["Roma", "Italia", "Hispania"])
        return ex

    def test_same_card_same_id_across_builds(self):
        from latincy_learn.bank import serialize_exercises
        assert serialize_exercises([self._cloze()])[0]["id"] == serialize_exercises([self._cloze()])[0]["id"]

    def test_shape_and_duplicates(self):
        import re
        from latincy_learn.bank import serialize_exercises
        ids = [i["id"] for i in serialize_exercises([self._cloze(), self._cloze()])]
        assert re.fullmatch(r"mc_cloze_[0-9a-f]{8}", ids[0]) and ids[1] == ids[0] + "-2"

    def test_changed_answer_changes_id_and_metadata_does_not(self):
        from latincy_learn.bank import content_id
        item = serialize_exercise(self._cloze(), "x")
        assert content_id({**item, "correct_answer": "Roma"}) != content_id(item)
        assert content_id({**item, "metadata": {"model": "other"}, "id": "y"}) == content_id(item)

    def test_bank_order_does_not_move_ids(self):
        from latincy_learn.bank import serialize_exercises
        a, b = self._cloze(0), self._cloze(1)
        assert {i["id"] for i in serialize_exercises([a, b])} == {i["id"] for i in serialize_exercises([b, a])}


class TestStems:
    """A stem is the exercise, whatever wrong options were drawn for the card."""

    @staticmethod
    def _cloze(target_idx=0, distractors=("Roma", "Italia", "Hispania")):
        ex = ClozeExercise(nlp=make_mock_nlp())
        ex.prepare(sentence="Gallia est omnis divisa", target_idx=target_idx, distractors=list(distractors))
        return ex

    def test_other_options_same_stem_other_id(self):
        from latincy_learn.bank import serialize_exercises
        a, = serialize_exercises([self._cloze()])
        b, = serialize_exercises([self._cloze(distractors=("Creta", "Sicilia", "Graecia"))])
        assert a["stem"] == b["stem"] and a["id"] != b["id"]

    def test_other_target_other_stem(self):
        from latincy_learn.bank import serialize_exercises
        a, b = serialize_exercises([self._cloze(0), self._cloze(1)])
        assert a["stem"] != b["stem"]

    def test_stem_shape_and_every_item_has_one(self):
        import re
        from latincy_learn.bank import serialize_exercises
        items = serialize_exercises([self._cloze(), self._cloze(1)])
        assert all(re.fullmatch(r"mc_cloze_[0-9a-f]{8}", i["stem"]) for i in items)
