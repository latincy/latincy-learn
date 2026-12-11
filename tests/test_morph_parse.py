"""Tests for the morphology parse drill exercise."""
import json

from tests.conftest import make_mock_doc, make_mock_nlp, make_mock_token
from latincy_learn.exercises.morph_parse import (
    MorphParseExercise,
    _REMORPH,
    _norm,
    _ordered_features,
    traditional_tense,
)
from latincy_learn.generation import make_morph_parse_exercise
from latincy_learn.bank import serialize_exercise


class TestFeatureOrdering:
    def test_nominal_is_gender_number_case(self):
        assert _ordered_features(["Case", "Number", "Gender"]) == ["Gender", "Number", "Case"]

    def test_adjective_appends_degree(self):
        assert _ordered_features(["Case", "Degree", "Gender", "Number"]) == \
            ["Gender", "Number", "Case", "Degree"]

    def test_verb_is_person_number_tense_mood_voice(self):
        feats = ["Voice", "Mood", "Tense", "Number", "Person", "VerbForm"]
        assert _ordered_features(feats) == ["Person", "Number", "Tense", "Mood", "Voice"]

    def test_participle_is_gnc_then_verbal(self):
        feats = ["VerbForm", "Voice", "Tense", "Case", "Number", "Gender"]
        assert _ordered_features(feats) == \
            ["Gender", "Number", "Case", "Tense", "Voice"]


class TestTraditionalTense:
    def test_agrees_with_the_remorpher_table(self):
        # latincy-pipelines scripts/functions.py::_TENSE_MAP, as of la_core_web_lg 3.9.8
        assert _REMORPH == {
            ("Pres", "Imp"): "present", ("Past", "Imp"): "imperfect", ("Fut", "Imp"): "future",
            ("Past", "Perf"): "perfect", ("Pqp", "Perf"): "pluperfect", ("Fut", "Perf"): "future perfect",
        }
        for (tense, aspect), name in _REMORPH.items():
            assert traditional_tense({"Tense": tense, "Aspect": aspect}) == name

    def test_names_what_needs_no_aspect(self):
        # the model omits Aspect on many presents and on the pluperfect
        assert traditional_tense({"Tense": "Pres"}) == "present"
        assert traditional_tense({"Tense": "Pqp"}) == "pluperfect"
        assert traditional_tense({"Tense": "Imp"}) == "imperfect"

    def test_undecidable_is_none(self):
        assert traditional_tense({"Tense": "Past"}) is None
        assert traditional_tense({"Tense": "Fut"}) is None
        assert traditional_tense({"Aspect": "Perf", "VerbForm": "Part"}) is None


def _verb_nlp(text, **feats):
    tokens = [make_mock_token(text, lemma=text, pos="VERB", i=0, morph_features=feats)]
    return make_mock_nlp({text: tokens})


_PERDUXIT = {"Aspect": "Perf", "Mood": "Ind", "Number": "Sing", "Person": "3",
             "Tense": "Past", "VerbForm": "Fin", "Voice": "Act"}


class TestFiniteVerbParse:
    def test_verbform_is_given_not_asked(self):
        ex = MorphParseExercise(nlp=_verb_nlp("perduxit", **_PERDUXIT))
        ex.prepare(sentence="perduxit", target_idx=0)
        pres = ex.present()
        assert pres["features"] == ["Person", "Number", "Tense", "Mood", "Voice"]
        assert "VerbForm" not in pres["options"] and "Aspect" not in pres["options"]
        assert pres["given"] == {"VerbForm": "Fin"}

    def test_perfect_is_perfect_not_past(self):
        ex = MorphParseExercise(nlp=_verb_nlp("perduxit", **_PERDUXIT))
        ex.prepare(sentence="perduxit", target_idx=0)
        assert ex._expected["Tense"] == "perfect"
        assert ex.present()["options"]["Tense"] == [
            "present", "imperfect", "future", "perfect", "pluperfect", "future perfect"]
        right = {"Person": "3", "Number": "Sing", "Tense": "perfect", "Mood": "Ind", "Voice": "Act"}
        assert ex.evaluate(right).correct is True
        assert ex.evaluate({**right, "Tense": "Perf"}).correct is True
        assert ex.evaluate({**right, "Tense": "Past"}).correct is False
        assert ex.evaluate({**right, "Tense": "imperfect"}).correct is False

    def test_imperfect_shares_the_ud_tense_but_not_the_answer(self):
        feats = {**_PERDUXIT, "Aspect": "Imp"}
        ex = MorphParseExercise(nlp=_verb_nlp("currebat", **feats))
        ex.prepare(sentence="currebat", target_idx=0)
        assert ex._expected["Tense"] == "imperfect"
        right = {"Person": "3", "Number": "Sing", "Tense": "Imp", "Mood": "Ind", "Voice": "Act"}
        assert ex.evaluate(right).correct is True
        assert ex.evaluate({**right, "Tense": "perfect"}).correct is False

    def test_undecided_tense_is_not_asked(self):
        feats = {k: v for k, v in _PERDUXIT.items() if k != "Aspect"}
        ex = MorphParseExercise(nlp=_verb_nlp("perduxit", **feats))
        ex.prepare(sentence="perduxit", target_idx=0)
        assert ex.present()["features"] == ["Person", "Number", "Mood", "Voice"]

    def test_serialized_bank_carries_given_and_key(self):
        ex = make_morph_parse_exercise(_verb_nlp("perduxit", **_PERDUXIT), "perduxit")
        item = serialize_exercise(ex, "morph_parse_001")
        assert item["display"]["given"] == {"VerbForm": "Fin"}
        assert item["expected_morph"]["Tense"] == "perfect"
        assert "VerbForm" not in item["expected_morph"]


class TestVerbFormPrior:
    _INF = {"VerbForm": "Inf", "Voice": "Pass"}

    def test_plain_parse_presumes_a_finite_verb(self):
        assert make_morph_parse_exercise(_verb_nlp("amari", **self._INF), "amari") is None

    def test_another_form_can_be_the_prior(self):
        ex = make_morph_parse_exercise(_verb_nlp("amari", **self._INF), "amari", verb_forms=("Inf",))
        assert ex is not None
        pres = ex.present()
        assert pres["features"] == ["Voice"] and pres["given"] == {"VerbForm": "Inf"}


def _nlp_with_poetis():
    tokens = [
        make_mock_token(
            "poetis", lemma="poeta", pos="NOUN", i=0,
            morph_features={"Case": "Abl", "Number": "Plur", "Gender": "Fem"},
        ),
    ]
    return make_mock_nlp({"poetis": tokens})


class TestMorphParseExercise:
    def test_present_lists_features_and_options(self):
        nlp = _nlp_with_poetis()
        ex = MorphParseExercise(nlp=nlp)
        ex.prepare(sentence="poetis", target_idx=0)
        pres = ex.present()
        assert pres["type"] == "morph_parse"
        assert set(pres["features"]) == {"Case", "Number", "Gender"}
        assert "Abl" in pres["options"]["Case"]
        # Clean sentence + separate target form (UI highlights it, no brackets).
        assert pres["form"] == "poetis"
        assert "poetis" in pres["sentence"] and "[" not in pres["sentence"]

    def test_evaluate_all_correct(self):
        nlp = _nlp_with_poetis()
        ex = MorphParseExercise(nlp=nlp)
        ex.prepare(sentence="poetis", target_idx=0)
        result = ex.evaluate({"Case": "Abl", "Number": "Plur", "Gender": "Fem"})
        assert result.correct is True

    def test_evaluate_partial_is_incorrect(self):
        nlp = _nlp_with_poetis()
        ex = MorphParseExercise(nlp=nlp)
        ex.prepare(sentence="poetis", target_idx=0)
        result = ex.evaluate({"Case": "Nom", "Number": "Plur", "Gender": "Fem"})
        assert result.correct is False
        assert result.detail["correct_count"] == 2
        assert result.detail["total"] == 3

    def test_accepts_full_value_names(self):
        nlp = _nlp_with_poetis()
        ex = MorphParseExercise(nlp=nlp)
        ex.prepare(sentence="poetis", target_idx=0)
        result = ex.evaluate(
            {"Case": "ablative", "Number": "plural", "Gender": "feminine"}
        )
        assert result.correct is True

    def test_accepts_string_answer(self):
        nlp = _nlp_with_poetis()
        ex = MorphParseExercise(nlp=nlp)
        ex.prepare(sentence="poetis", target_idx=0)
        result = ex.evaluate("Case=Abl, Number=Plur, Gender=Fem")
        assert result.correct is True

    def test_norm_maps_full_names(self):
        assert _norm("Ablative") == "abl"
        assert _norm("PLUR") == "plur"


def _nlp_with_puellis():
    """A parse the lexicon agrees with. The factory no longer asks about
    "poetis" tagged feminine (see tests/test_sweep_generation.py)."""
    tokens = [
        make_mock_token(
            "puellis", lemma="puella", pos="NOUN", i=0,
            morph_features={"Case": "Abl", "Number": "Plur", "Gender": "Fem"},
        ),
    ]
    return make_mock_nlp({"puellis": tokens})


class TestMakeMorphParseExercise:
    def test_returns_exercise_for_token_with_morph(self):
        nlp = _nlp_with_puellis()
        ex = make_morph_parse_exercise(nlp, "puellis")
        assert ex is not None
        assert ex._expected == {"Case": "Abl", "Number": "Plur", "Gender": "Fem"}

    def test_returns_none_without_morph(self):
        tokens = [make_mock_token("et", lemma="et", pos="CCONJ", i=0, morph_features={})]
        nlp = make_mock_nlp({"et": tokens})
        assert make_morph_parse_exercise(nlp, "et") is None


class TestSerializeMorphParse:
    def test_serializes_expected_morph(self):
        nlp = _nlp_with_puellis()
        ex = make_morph_parse_exercise(nlp, "puellis")
        result = serialize_exercise(ex, "morph_parse_001")
        assert result["type"] == "morph_parse"
        assert result["expected_morph"] == {"Case": "Abl", "Number": "Plur", "Gender": "Fem"}
        assert "features" in result["display"]
        assert "Case=Abl" in result["correct_answer"]
        json.dumps(result)  # must be JSON-safe

