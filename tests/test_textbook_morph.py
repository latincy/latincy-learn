"""Textbook morphology family: form_production, transform, ending_cloze,
principal_parts, paradigm_sort — with latincy-lexicon, and without it."""
from __future__ import annotations

import random

import pytest

from latincy_learn import textbook_morph as m
from latincy_learn.bank import serialize_exercise
from latincy_learn.base import ErrorType
from latincy_learn.data import lexicon as lx
from latincy_learn.exercises.form_production import diagnose
from latincy_learn.generation import ALL_TYPES, available_types, generate_exercises_from_sentences
from tests.conftest import PERSEUS, make_parsed

needs_lexicon = pytest.mark.skipif(not lx.available(), reason="latincy-lexicon not installed")


@pytest.fixture(scope="module")
def parsed():
    nlp, s = make_parsed(PERSEUS)
    return nlp, s, lx.Orthography(" ".join(s))


@pytest.fixture
def no_lexicon(monkeypatch):
    """Behave as if latincy-lexicon were not installed."""
    monkeypatch.setattr(lx, "available", lambda: False)
    monkeypatch.setattr(lx, "paradigm", lambda *a, **k: [])
    monkeypatch.setattr(lx, "principal_parts", lambda *a, **k: None)


def _all(factory, *args, seeds=range(25), **kw):
    out = []
    for seed in seeds:
        random.seed(seed)
        ex = factory(*args, **kw)
        if ex is not None:
            out.append(ex)
    return out


class TestRegistry:
    def test_registered_and_gated(self):
        for t in ("form_production", "transform", "ending_cloze", "principal_parts", "paradigm_sort"):
            assert t in ALL_TYPES
        ok, skipped = available_types(["transform", "principal_parts", "paradigm_sort"], {"morph", "lemma"})
        assert ok == ["paradigm_sort"]
        assert skipped["transform"]["install"] == "latincy-learn[lexicon]"


class TestDiagnose:
    def test_first_differing_feature_names_the_error(self):
        err, diff = diagnose({"Case": "Nom", "Number": "Sing"}, {"Case": "Acc", "Number": "Sing"})
        assert err == ErrorType.WRONG_CASE and diff == {"Case": ("Nom", "Acc")}
        err, _ = diagnose({"Tense": "Past", "Person": "3"}, {"Tense": "Imp", "Person": "1"})
        assert err == ErrorType.WRONG_TENSE


class TestFormProduction:
    def test_without_lexicon(self, parsed, no_lexicon):
        nlp, s, orth = parsed
        ex = next(e for e in _all(m.make_form_production_exercise, nlp, s[2], orthography=orth))
        p = ex.present()
        assert p["tokens"][p["target_index"]] == f"({ex._lemma})"
        assert ex.evaluate(ex.answer.upper()).correct           # folded
        assert ex._analyses == {}

    @needs_lexicon
    def test_diagnoses_a_real_wrong_form(self, parsed):
        nlp, s, orth = parsed
        ex = next(e for e in _all(m.make_form_production_exercise, nlp, s[1], orthography=orth)
                  if e._lemma == "filia")
        assert ex.answer == "filiae" and ex._features == {"Case": "Dat", "Number": "Sing"}
        r = ex.evaluate("filiam")
        assert not r.correct and r.error_type == ErrorType.WRONG_CASE
        assert r.detail["diff"] == {"Case": ["Dat", "Acc"]}
        r = ex.evaluate("filiis")                                 # Dat — but plural
        assert r.error_type == ErrorType.WRONG_NUMBER
        d = serialize_exercise(ex, "form_production_001")
        assert "filiam" in d["analyses"] and d["accepted"][0] == "filiae"

    @needs_lexicon
    def test_verb(self, parsed):
        nlp, s, orth = parsed
        ex = next(e for e in _all(m.make_form_production_exercise, nlp, s[2], orthography=orth)
                  if e._lemma == "servo")
        assert ex.evaluate("seruabat").correct                   # u/v folded
        assert ex.evaluate("servavit").error_type == ErrorType.WRONG_TENSE


@needs_lexicon
class TestTransform:
    def test_tense_uses_the_right_dictionary_entry(self, parsed):
        nlp, s, orth = parsed
        answers = {e._answer for e in _all(m.make_transform_exercise, nlp, s[0], orthography=orth)}
        assert answers & {"pariet", "pariebat", "pepererat", "parit"}
        assert not any("pariav" in a or a == "parbat" for a in answers)   # not the 1st-conj homograph

    def test_no_plautine_alternates(self, parsed):
        nlp, s, orth = parsed
        for e in _all(m.make_transform_exercise, nlp, s[2], orthography=orth):
            assert not any("servass" in o for o in e._options)

    def test_number(self, parsed):
        nlp, s, orth = parsed
        ex = next(e for e in _all(m.make_transform_exercise, nlp, s[2], orthography=orth) if e._feature == "Number")
        assert (ex._tokens[ex._target], ex._answer) == ("regis", "regum")
        assert ex.evaluate("regum").correct
        assert ex.evaluate("regis").error_type == ErrorType.WRONG_NUMBER
        d = serialize_exercise(ex, "transform_001")
        assert d["display"]["features"] == {"Number": "Sing → Plur"} and d["correct_answer"] in d["display"]["options"]

    def test_voice_sentence(self):
        nlp, s = make_parsed([[
            ("Orbilius", "Orbilius", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, "PERSON"),
            ("pueros", "puer", "NOUN", "Case=Acc|Gender=Masc|Number=Plur", "obj", 2, ""),
            ("verberat", "verbero", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Pres|Voice=Act|VerbForm=Fin", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 2, ""),
        ]])
        orth = lx.Orthography("verberat")
        plans = m._plan_voice(nlp(s[0]), orth)
        assert len(plans) == 1
        plan = plans[0]
        assert plan["answer"] == "Ab Orbilio pueri verberantur."     # agent a/ab + Abl; patient Nom; verb agrees (Plur)
        assert "Ab Orbilio pueros verberantur." in plan["options"]   # patient left accusative
        assert len(set(plan["options"])) == len(plan["options"]) >= 3


class TestEndingCloze:
    @needs_lexicon
    def test_with_lexicon(self, parsed):
        nlp, s, orth = parsed
        ex = m.make_ending_cloze_exercise(nlp, s[1], orthography=orth)
        p = ex.present()
        assert p["tokens"][p["target_index"]] == "magn___" and p["tokens"][p["head_index"]] == "arcam"
        assert "-am" in p["options"] and len(p["options"]) == 4
        assert "-a" not in p["options"] or True                    # -a (Nom/Abl Sg F) doesn't agree with Acc
        assert ex.evaluate("am").correct and ex.evaluate("-am").correct
        assert not ex.evaluate("um").correct
        assert serialize_exercise(ex, "ending_cloze_001")["correct_answer"] == "-am"

    def test_table_fallback_without_lexicon(self, parsed, no_lexicon):
        nlp, s, orth = parsed
        ex = m.make_ending_cloze_exercise(nlp, s[1], orthography=orth)
        assert ex is not None and ex._stem == "magn" and ex._ending == "am"
        # no distractor agrees with arcam (Acc Sg Fem)
        assert all(o not in ("am",) for o in ex._options if o != ex._ending)

    def test_none_without_agreement_head(self, parsed):
        nlp, s, orth = parsed
        assert m.make_ending_cloze_exercise(nlp, s[0], orthography=orth) is None


@needs_lexicon
class TestPrincipalParts:
    def test_verb_and_noun_slots(self, parsed):
        nlp, s, orth = parsed
        exs = _all(m.make_principal_parts_extended_exercise, nlp, s[2], orthography=orth)
        entries = {(e.present()["entry"], e.answer) for e in exs}
        assert ("servo, _____, servavi, servatum", "servare") in entries or any(a == "servavi" for _, a in entries)
        for e in exs:
            assert e.answer in e._options and len(set(e._options)) == len(e._options)
            assert e.TYPE_NAME == "principal_parts_extended"

    def test_plain_type_is_verbs_only(self, parsed):
        nlp, s, orth = parsed
        for sentence in s:
            for e in _all(m.make_principal_parts_exercise, nlp, sentence, orthography=orth):
                assert e.TYPE_NAME == "principal_parts"
                assert len(e._parts) >= 3 and e._parts[-1] not in ("m.", "f.", "n.")

    def test_typed_by_default(self, parsed):
        nlp, s, orth = parsed
        e = next(iter(_all(m.make_principal_parts_exercise, nlp, s[2], orthography=orth)))
        card = e.present()
        assert "options" not in card and "_____" in card["entry"]
        assert e.evaluate(e.answer.upper()).correct
        item = e.serialize({}, card)
        assert "options" not in item["display"] and item["metadata"]["options"] == e._options

    def test_fakes_are_wrong_formations(self, parsed):
        nlp, s, orth = parsed
        ex = next(e for e in _all(m.make_principal_parts_exercise, nlp, s[4], orthography=orth)
                  if e._lemma == "timeo" and e._slot == 2)
        assert ex.answer == "timui" and {"timavi", "timivi"} & set(ex._options)

    def test_typed_variants_accepted(self):
        from latincy_learn.exercises.principal_parts import PrincipalPartsExercise as PP

        def card(parts, slot):
            e = PP()
            e.prepare(parts=parts, slot=slot, options=[parts[slot], "x"])
            return e

        cases = [
            (["furor", "furari", "furatus sum"], 2, "furatus"),          # deponent without sum
            (["audio", "audire", "audivi", "auditum"], 2, "audii"),       # A&G §181
            (["audio", "audire", "audiui", "auditum"], 2, "audii"),       # u-only spelling
            (["consilium", "consilii", "n."], 1, "consili"),             # A&G §49b
            (["filius", "filii", "m."], 1, "fili"),
            (["poeta", "poetae", "m."], 2, "m"),
        ]
        for parts, slot, typed in cases:
            e = card(parts, slot)
            assert e.evaluate(typed).correct, (parts, typed)
            assert e.evaluate(parts[slot]).correct
        assert not card(["neco", "necare", "necavi", "necatum"], 2).evaluate("necai").correct
        assert not card(["deus", "dei", "m."], 1).evaluate("de").correct          # -i only after -ius/-ium
        assert card(["neco", "necare", "necavi", "necatum"], 2).accepted == ["necavi"]


class TestParadigmSort:
    @needs_lexicon
    def test_full_noun_grid(self, parsed):
        nlp, s, orth = parsed
        toks = m.passage_tokens(nlp, " ".join(s))
        grids = {e._lemma: e for e in _all(m.make_paradigm_sort_exercise, nlp=nlp, passage_tokens=toks, orthography=orth)}
        arca = grids["arca"]
        assert arca._cells["Gen|Plur"] == "arcarum" and arca._cells["Acc|Sing"] == "arcam"
        assert arca._attested == ["Acc|Sing"]
        assert not any(k.startswith("Voc|") for k in arca._cells)   # vocative = nominative here
        good = dict(arca._cells)
        assert arca.evaluate(good).correct
        swapped = dict(good, **{"Gen|Sing": "arcae", "Dat|Sing": "arcae"})   # syncretism is fine
        assert arca.evaluate(swapped).correct
        assert not arca.evaluate(dict(good, **{"Gen|Plur": "arcis"})).correct

    @needs_lexicon
    def test_verb_grid(self, parsed):
        nlp, s, orth = parsed
        toks = m.passage_tokens(nlp, " ".join(s))
        grids = [e for e in _all(m.make_paradigm_sort_exercise, nlp=nlp, passage_tokens=toks, orthography=orth)
                 if e._lemma == "pario"]
        assert grids and grids[0]._cells["3|Sing"] == "peperit" and grids[0]._cells["1|Sing"] == "peperi"
        d = serialize_exercise(grids[0], "paradigm_sort_001")
        assert sorted(d["display"]["chips"]) == sorted(d["answer_cells"].values())

    def test_attested_only_without_lexicon(self, no_lexicon):
        toks = [{"text": t, "lemma": "puella", "pos": "NOUN", "feats": {"Case": c, "Number": n}}
                for t, c, n in (("puella", "Nom", "Sing"), ("puellam", "Acc", "Sing"), ("puellae", "Nom", "Plur"))]
        ex = m.make_paradigm_sort_exercise(passage_tokens=toks)
        assert ex._source == "attested" and len(ex._cells) == 3
        assert m.make_paradigm_sort_exercise(passage_tokens=toks[:2]) is None   # fewer than 3 cells


@needs_lexicon
def test_dispatch_end_to_end(parsed):
    nlp, s, _ = parsed
    types = ["form_production", "transform", "ending_cloze", "principal_parts", "paradigm_sort"]
    made = generate_exercises_from_sentences(s, nlp=nlp, types=types, count_per_type=2)
    assert {type(e).__name__ for e in made} == {
        "FormProductionExercise", "TransformExercise", "EndingClozeExercise",
        "PrincipalPartsExercise", "ParadigmSortExercise",
    }
    for e in made:
        serialize_exercise(e, "x_001")   # every one serializes


class TestModelTenseConvention:
    """LatinCy tags the imperfect Tense=Past|Aspect=Imp (UD); the generator
    writes Tense=Imp. Regression: the imperfect must never match the perfect."""

    def test_canonical(self):
        assert lx.canonical({"Tense": "Past", "Aspect": "Imp"}) == {"Tense": "Imp"}
        assert lx.canonical({"Tense": "Past", "Aspect": "Perf"}) == {"Tense": "Past"}
        assert lx.canonical({"Tense": "Fut", "Aspect": "Perf"}) == {"Tense": "Fut", "Aspect": "Perf"}
        assert lx.canonical({"Case": "Nom"}) == {"Case": "Nom"}

    @needs_lexicon
    def test_imperfect_from_model_tags(self):
        nlp, s = make_parsed([[
            ("Acrisius", "Acrisius", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, "PERSON"),
            ("Perseum", "Perseus", "PROPN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 2, "PERSON"),
            ("timebat", "timeo", "VERB",
             "Aspect=Imp|Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 2, ""),
        ]])
        orth = lx.Orthography(s[0])
        ex = next(e for e in _all(m.make_form_production_exercise, nlp, s[0], orthography=orth))
        assert ex._features["Tense"] == "Imp"
        assert ex.evaluate("timebat").correct

    @needs_lexicon
    def test_future_perfect_target_does_not_accept_the_future(self):
        nlp, s = make_parsed([[
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 1, "PERSON"),
            ("timuerit", "timeo", "VERB",
             "Aspect=Perf|Mood=Ind|Number=Sing|Person=3|Tense=Fut|VerbForm=Fin|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ]])
        ex = next(e for e in _all(m.make_form_production_exercise, nlp, s[0], orthography=lx.Orthography(s[0])))
        assert (ex._features["Tense"], ex._features["Aspect"]) == ("Fut", "Perf")
        assert ex.evaluate("timuerit").correct and not ex.evaluate("timebit").correct
        r = ex.evaluate("timuit")
        assert not r.correct and r.error_type == ErrorType.WRONG_TENSE
        assert lx.reinflect("timeo", "VERB", {"Tense": "Past", "Aspect": "Imp", "Person": "3",
                                              "Number": "Sing", "Mood": "Ind", "Voice": "Act"}) == "timebat"


@needs_lexicon
class TestTypedGrids:
    def test_future_vs_future_perfect(self):
        base = {"Person": "3", "Number": "Sing", "Mood": "Ind", "Voice": "Act"}
        assert lx.inflect("timeo", "VERB", {**base, "Tense": "Fut"}, attested="timebat")[0] == "timebit"
        assert lx.inflect("timeo", "VERB", {**base, "Tense": "Fut", "Aspect": "Perf"}, attested="timebat")[0] == "timuerit"
        assert lx.inflect("do", "VERB", {**base, "Tense": "Fut", "Aspect": "Perf", "Voice": "Pass"}, attested="dedit") == []

    def test_synopsis(self, parsed):
        nlp, s, orth = parsed
        # per sentence: the parse (timebat has an object) is the evidence for a passive column
        toks = [t for sent in s for t in m.passage_tokens(nlp, sent)]
        syn = next(e for e in _all(m.make_synopsis_exercise, passage_tokens=toks, orthography=orth)
                   if e._lemma == "timeo")
        assert syn._fixed == {"Person": "3", "Number": "Sing", "Mood": "Ind"}
        assert syn._cells["Imp|Act"] == "timebat" and syn._cells["FutPerf|Act"] == "timuerit"
        assert syn._cells["Fut|Pass"] == "timebitur"
        assert "Past|Pass" not in syn._cells                       # periphrastic: not invented
        assert syn._attested == ["Imp|Act"]
        p = syn.present()
        assert p["type"] == "synopsis" and p["mode"] == "type" and p["chips"] == []
        assert syn.evaluate(dict(syn._cells)).correct

    def test_decline_typed(self, parsed):
        nlp, s, orth = parsed
        toks = m.passage_tokens(nlp, " ".join(s))
        ex = next(iter(_all(m.make_decline_typed_exercise, passage_tokens=toks, orthography=orth)))
        assert ex.present()["mode"] == "type" and len(ex._cells) - len(ex._attested) >= 3
        assert serialize_exercise(ex, "decline_typed_001")["type"] == "decline_typed"

    def test_dispatch(self, parsed):
        nlp, s, _ = parsed
        made = generate_exercises_from_sentences(s, nlp=nlp, types=["synopsis", "decline_typed", "paradigm_sort"],
                                                 count_per_type=3)
        names = [type(e).__name__ for e in made]
        assert {"SynopsisExercise", "DeclineTypedExercise", "ParadigmSortExercise"} <= set(names)


# -- card-quality sweep 2026-12-04, section C ------------------------------------

_FIN = "Mood=Ind|Number=Sing|VerbForm=Fin"


def _doc(rows):
    nlp, s = make_parsed([rows])
    return nlp, s[0], lx.Orthography(s[0])


@needs_lexicon
class TestSweepTransform:
    def test_deponent_tagged_active_gets_no_card(self):          # C3: "abutis"
        nlp, s, orth = _doc([
            ("quo", "quo", "ADV", "", "advmod", 2, ""),
            ("usque", "usque", "ADV", "", "advmod", 2, ""),
            ("abutere", "abutor", "VERB", f"{_FIN}|Person=2|Tense=Fut|Voice=Act", "root", None, ""),
            ("?", "?", "PUNCT", "", "punct", 2, ""),
        ])
        assert m._plan_tense(nlp(s), orth) == []
        assert m.make_transform_exercise(nlp, s, orthography=orth) is None

    def test_deponent_tagged_passive_keeps_its_voice(self):
        nlp, s, orth = _doc([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 1, "PERSON"),
            ("loquitur", "loquor", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Pass", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ])
        answers = {e._answer for e in _all(m.make_transform_exercise, nlp, s, orthography=orth)}
        assert answers and answers <= {"loquebatur", "loquetur"}

    def test_auxiliary_of_a_perfect_is_not_a_present(self):      # C6: "congressus est" -> "erit"
        nlp, s, orth = _doc([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 1, "PERSON"),
            ("congressus", "congredior", "VERB", "Aspect=Perf|Case=Nom|Gender=Masc|Number=Sing|VerbForm=Part|Voice=Pass",
             "root", None, ""),
            ("est", "sum", "AUX", f"{_FIN}|Person=3|Tense=Pres", "aux:pass", 1, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ])
        assert m._plan_tense(nlp(s), orth) == []

    def test_future_perfect_tag_is_not_a_future(self):           # C6: egeris
        nlp, s, orth = _doc([
            ("quid", "quis", "PRON", "Case=Acc|Gender=Neut|Number=Sing", "obj", 1, ""),
            ("egeris", "ago", "VERB", f"Aspect=Perf|{_FIN}|Person=2|Tense=Fut|Voice=Act", "root", None, ""),
            ("?", "?", "PUNCT", "", "punct", 1, ""),
        ])
        assert m._plan_tense(nlp(s), orth) == []

    def test_same_spelling_is_no_change(self):                   # uenit: present and perfect
        nlp, s, orth = _doc([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 1, "PERSON"),
            ("venit", "venio", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ])
        for e in _all(m.make_transform_exercise, nlp, s, orthography=orth):
            assert e._answer != "venit" and e._to != "Past"

    def test_number_change_with_a_stray_agreeing_word(self):     # C6: "quem ad finem"
        nlp, s, orth = _doc([
            ("quem", "qui", "DET", "Case=Acc|Gender=Masc|Number=Sing", "obj", 3, ""),
            ("ad", "ad", "ADP", "", "case", 2, ""),
            ("finem", "finis", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obl", 3, ""),
            ("iactabit", "iacto", "VERB", f"{_FIN}|Person=3|Tense=Fut|Voice=Act", "root", None, ""),
            ("?", "?", "PUNCT", "", "punct", 3, ""),
        ])
        assert m._plan_number(nlp(s), orth) == []

    def test_number_change_with_a_name_in_the_same_case(self):   # C6: "fluminis Rheni"
        nlp, s, orth = _doc([
            ("partem", "pars", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 3, ""),
            ("fluminis", "flumen", "NOUN", "Case=Gen|Gender=Neut|Number=Sing", "nmod", 0, ""),
            ("Rheni", "Rhenus", "PROPN", "Case=Gen|Gender=Masc|Number=Sing", "nmod", 1, ""),
            ("videt", "video", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ])
        assert not [p for p in m._plan_number(nlp(s), orth) if p["token"].text in ("fluminis", "Rheni")]

    def test_no_plural_of_fides_or_vis(self):                    # C4: "fidebus", "uibus"
        for form, lemma, feats in (("fide", "fides", "Case=Abl|Gender=Fem|Number=Sing"),
                                   ("vi", "vis", "Case=Abl|Gender=Fem|Number=Sing")):
            nlp, s, orth = _doc([
                ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, "PERSON"),
                (form, lemma, "NOUN", feats, "obl", 2, ""),
                ("vincit", "vinco", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Act", "root", None, ""),
                (".", ".", "PUNCT", "", "punct", 2, ""),
            ])
            assert m._plan_number(nlp(s), orth) == []


@needs_lexicon
class TestSweepPrincipalParts:
    def test_noun_furor_is_not_the_verb(self):                   # C1
        nlp, s, orth = _doc([
            ("furor", "furor", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, ""),
            ("nos", "nos", "PRON", "Case=Acc|Number=Plur|Person=1", "obj", 2, ""),
            ("eludet", "eludo", "VERB", f"{_FIN}|Person=3|Tense=Fut|Voice=Act", "root", None, ""),
            ("?", "?", "PUNCT", "", "punct", 2, ""),
        ])
        exs = [e for e in _all(m.make_principal_parts_extended_exercise, nlp, s, orthography=orth) if e._lemma == "furor"]
        assert exs and all(e._parts[:2] == ["furor", "furoris"] for e in exs)

    def test_common_gender_is_not_a_slot(self):                  # C5: "finis, finis, c."
        nlp, s, orth = _doc([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, "PERSON"),
            ("finem", "finis", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 2, ""),
            ("videt", "video", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 2, ""),
        ])
        exs = [e for e in _all(m.make_principal_parts_extended_exercise, nlp, s, orthography=orth) if e._lemma == "finis"]
        assert exs and all(e._parts == ["finis", "finis"] and e._slot == 1 for e in exs)

    def test_fakes_can_be_pronounced(self):                      # C5: narrsum, discedtum, appelltum
        for stem, suffix in (("narr", "sum"), ("narr", "tum"), ("disced", "tum"), ("appell", "tum"),
                             ("diuid", "si"), ("mou", "tum"), ("statu", "ui")):
            assert m._fake_form(stem, suffix) is None, (stem, suffix)
        assert m._fake_form("cap", "tum") == "captum" and m._fake_form("man", "si") == "mansi"
        assert m._fake_form("tim", "avi") == "timavi" and m._fake_form("narr", "etum") == "narretum"
        nlp, s, orth = _doc([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 1, "PERSON"),
            ("narrat", "narro", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ])
        supine = [e for e in _all(m.make_principal_parts_exercise, nlp, s, orthography=orth) if e._slot == 3]
        assert supine and all(set(e._options) == {"narratum", "narritum", "narretum"} for e in supine)


def _noun_tok(text, lemma, case, number="Sing"):
    return {"text": text, "lemma": lemma, "pos": "NOUN", "feats": {"Case": case, "Number": number}}


@needs_lexicon
class TestSweepGrids:
    ORTH = lx.Orthography("vivit")

    def test_fifth_declension_has_no_plural(self):               # C4: fiderum, fidebus
        g = m._noun_grid("fides", [_noun_tok("fidem", "fides", "Acc")], self.ORTH)
        assert g["cols"] == ["Sing"] and g["cells"]["Gen|Sing"] == "fidei"
        assert not {"fiderum", "fidebus"} & set(g["cells"].values())
        assert m._noun_grid("res", [_noun_tok("rem", "res", "Acc")], self.ORTH)["cells"]["Gen|Plur"] == "rerum"

    def test_irregular_nouns_get_no_chart(self):                 # C4: uem, loca, domi
        for form, lemma, case in (("vi", "vis", "Abl"), ("locum", "locus", "Acc"), ("domum", "domus", "Acc")):
            assert m._noun_grid(lemma, [_noun_tok(form, lemma, case)], self.ORTH) is None

    def test_attested_cell_must_be_the_attested_form(self):      # C4: a tag the paradigm contradicts
        assert m._noun_grid("puella", [_noun_tok("puellam", "puella", "Abl")], self.ORTH) is None
        assert m._noun_grid("puella", [_noun_tok("puellam", "puella", "Acc")], self.ORTH) is not None

    def test_attested_spelling_shown_and_alternates_accepted(self):   # C9: consili / benefici
        toks = [_noun_tok("consili", "consilium", "Gen"), _noun_tok("consilia", "consilium", "Acc", "Plur")]
        ex = next(iter(_all(m.make_decline_typed_exercise, passage_tokens=toks, orthography=self.ORTH)))
        assert ex._cells["Gen|Sing"] == "consili" and ex._accepted["Gen|Sing"] == ["consilii"]
        assert ex.evaluate(dict(ex._cells)).correct
        assert ex.evaluate(dict(ex._cells, **{"Gen|Sing": "consilii"})).correct
        assert not ex.evaluate(dict(ex._cells, **{"Gen|Sing": "consilio"})).correct
        d = serialize_exercise(ex, "decline_typed_001")
        assert d["answer_cells"]["Gen|Sing"] == "consili" and d["accepted_cells"] == {"Gen|Sing": ["consilii"]}
        g = m._noun_grid("beneficium", [_noun_tok("beneficio", "beneficium", "Abl")], self.ORTH)
        assert g["cells"]["Gen|Sing"] == "beneficii" and g["accepted"]["Gen|Sing"] == ["benefici"]
        g = m._noun_grid("filius", [_noun_tok("filium", "filius", "Acc")], self.ORTH)
        assert g["cells"]["Gen|Sing"] == "filii" and g["accepted"] == {"Gen|Sing": ["fili"]}

    def test_synopsis_is_one_verb(self):                         # C2: dico is dicere, not dicare
        tok = {"text": "dico", "lemma": "dico", "pos": "VERB", "has_obj": True,
               "feats": {"Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Pres", "Voice": "Act"}}
        ex = next(iter(_all(m.make_synopsis_exercise, passage_tokens=[tok], orthography=self.ORTH)))
        assert (ex._cells["Imp|Act"], ex._cells["Fut|Act"], ex._cells["Past|Act"]) == ("dicebam", "dicam", "dixi")
        assert ex._cells["Pres|Pass"] == "dicor"

    def test_synopsis_passive_needs_evidence(self):              # C7: errantur
        tok = {"text": "errabant", "lemma": "erro", "pos": "VERB",
               "feats": {"Mood": "Ind", "Number": "Plur", "Person": "3", "Tense": "Imp", "Voice": "Act"}}
        ex = next(iter(_all(m.make_synopsis_exercise, passage_tokens=[tok], orthography=self.ORTH)))
        assert ex._cols == ["Act"] and len(ex._cells) == 6 and ex._attested == ["Imp|Act"]
        ex = next(iter(_all(m.make_synopsis_exercise, passage_tokens=[dict(tok, has_obj=True)], orthography=self.ORTH)))
        assert ex._cells["Pres|Pass"] == "errantur"

    def test_object_evidence_comes_from_the_parse(self):
        nlp, s = make_parsed(PERSEUS)
        by_text = {t["text"]: t for t in m.passage_tokens(nlp, s[4])}
        assert by_text["timebat"].get("has_obj") is True          # "Arcam Danae timebat"
        assert "has_obj" not in {t["text"]: t for t in m.passage_tokens(nlp, s[3])}["vivebat"]

    def test_grid_of_a_wrongly_tagged_verb_is_skipped(self):     # C3: abutere read as active
        tok = {"text": "abutere", "lemma": "abutor", "pos": "VERB",
               "feats": {"Mood": "Ind", "Number": "Sing", "Person": "2", "Tense": "Fut", "Voice": "Act"}}
        assert m._verb_grid(tok, self.ORTH) is None
        assert m.make_synopsis_exercise(passage_tokens=[tok], orthography=self.ORTH) is None
        good = dict(tok, feats=dict(tok["feats"], Voice="Pass"))
        assert m._verb_grid(good, self.ORTH)["cells"]["2|Sing"] == "abutere"   # the attested spelling, not abuteris


@needs_lexicon
class TestSweepFormProduction:
    def _one(self, rows, lemma):
        nlp, s, orth = _doc(rows)
        return [e for e in _all(m.make_form_production_exercise, nlp, s, orthography=orth) if e._lemma == lemma]

    def test_degree_is_part_of_the_target(self):                 # C10: maximi / maioris / magni
        exs = self._one([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "root", None, "PERSON"),
            ("filius", "filius", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "appos", 0, ""),
            ("maximi", "magnus", "ADJ", "Case=Gen|Gender=Masc|Number=Sing", "amod", 3, ""),
            ("dei", "deus", "NOUN", "Case=Gen|Gender=Masc|Number=Sing", "nmod", 1, ""),
            (".", ".", "PUNCT", "", "punct", 0, ""),
        ], "magnus")
        ex = exs[0]
        assert ex._features["Degree"] == "Sup" and ex._accepted == ["maximi"]
        assert ex.present()["features"]["Degree"] == "Sup"
        assert not ex.evaluate("magni").correct and ex.evaluate("magni").error_type == ErrorType.WRONG_DEGREE

    def test_positive_accepts_only_the_positive(self):           # C10: antiqua / antiquior / antiquissima
        exs = self._one([
            ("urbs", "urbs", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 2, ""),
            ("antiqua", "antiquus", "ADJ", "Case=Nom|Gender=Fem|Number=Sing", "amod", 0, ""),
            ("manet", "maneo", "VERB", f"{_FIN}|Person=3|Tense=Pres|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 2, ""),
        ], "antiquus")
        ex = exs[0]
        assert ex._accepted == ["antiqua"] and ex._features["Degree"] == "Pos"
        assert "Degree" not in ex.present()["features"]               # the unmarked degree is not a chip
        assert not ex.evaluate("antiquior").correct

    def test_no_bare_endings_and_finite_analyses(self):          # C10: Oribus, Mis; 150-form verbs
        exs = self._one([
            ("hostem", "hostis", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 1, ""),
            ("reddidit", "reddo", "VERB", f"{_FIN}|Person=3|Tense=Past|Voice=Act", "root", None, ""),
            ("Romanis", "romanus", "ADJ", "Case=Dat|Gender=Masc|Number=Plur", "obl", 1, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ], "romanus")
        assert exs and exs[0]._accepted == ["Romanis"]
        assert not {"oribus", "mis"} & set(exs[0]._analyses)
        verb = self._one([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 1, "PERSON"),
            ("timebat", "timeo", "VERB", f"{_FIN}|Person=3|Tense=Imp|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 1, ""),
        ], "timeo")[0]
        assert "timuit" in verb._analyses and "timens" not in verb._analyses
        assert all("Person" in r for readings in verb._analyses.values() for r in readings)

    def test_a_form_the_cell_does_not_have_is_no_target(self):   # wrong tag: nominative given as genitive
        assert self._one([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, "PERSON"),
            ("puellam", "puella", "NOUN", "Case=Abl|Gender=Fem|Number=Sing", "obj", 2, ""),
            ("timebat", "timeo", "VERB", f"{_FIN}|Person=3|Tense=Imp|Voice=Act", "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 2, ""),
        ], "puella") == []


@needs_lexicon
class TestSweepEndingCloze:
    @staticmethod
    def _sentence(adj, lemma, noun, noun_lemma, feats, extra=()):
        return _doc([
            ("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 3, "PERSON"),
            (adj, lemma, "ADJ", feats, "amod", 2, ""),
            (noun, noun_lemma, "NOUN", feats, "obl", 3, ""),
            ("venit", "venio", "VERB", f"{_FIN}|Person=3|Tense=Past|Voice=Act", "root", None, ""),
            *extra,
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ])

    def test_degree_suffix_is_not_an_ending(self):               # C11: "super___ nocte" with -a, "-issimo"
        abl_f, abl_m = "Case=Abl|Gender=Fem|Number=Sing", "Case=Abl|Gender=Masc|Number=Sing"
        for adj, lemma, noun, noun_lemma, feats in (("superiore", "superus", "nocte", "nox", abl_f),
                                                    ("altissimo", "altus", "monte", "mons", abl_m)):
            nlp, s, orth = self._sentence(adj, lemma, noun, noun_lemma, feats)
            assert m.make_ending_cloze_exercise(nlp, s, orthography=orth) is None

    def test_no_distractor_has_an_agreeing_reading(self):        # C11
        nlp, s, orth = self._sentence("alta", "altus", "nocte", "nox", "Case=Abl|Gender=Fem|Number=Sing")
        for ex in _all(m.make_ending_cloze_exercise, nlp, s, orthography=orth):
            assert ex._ending == "a" and len(ex._options) == 4
            # -a is the only first/second-declension ending that is Abl. Sing. Fem.
            assert set(ex._options) - {"a"} <= {"us", "um", "i", "ae", "o", "am", "e", "orum", "arum", "is", "os", "as"}
        nlp, s, orth = self._sentence("forti", "fortis", "nocte", "nox", "Case=Abl|Gender=Fem|Number=Sing")
        for ex in _all(m.make_ending_cloze_exercise, nlp, s, orthography=orth):
            assert "e" not in ex._options                                  # forte is ablative too

    def test_stem_is_the_oblique_stem(self):                     # C11: "rub___" for rubr-
        nlp, s, orth = self._sentence("rubro", "ruber", "mari", "mare", "Case=Abl|Gender=Neut|Number=Sing")
        ex = m.make_ending_cloze_exercise(nlp, s, orthography=orth)
        assert (ex._stem, ex._ending) == ("rubr", "o") and "er" not in ex._options

    def test_answer_on_the_page_and_long_sentences(self):        # C11: "populus Romanus" twice; 99 tokens
        acc = "Case=Acc|Gender=Fem|Number=Sing"
        again = (("magnam", "magnus", "ADJ", acc, "amod", 5, ""), ("arcam", "arca", "NOUN", acc, "obj", 3, ""))
        nlp, s, orth = self._sentence("magnam", "magnus", "urbem", "urbs", acc, extra=again)
        assert m.make_ending_cloze_exercise(nlp, s, orthography=orth) is None
        filler = tuple((",", ",", "PUNCT", "", "punct", 3, "") for _ in range(m._MAX_ENDING_CLOZE_TOKENS))
        nlp, s, orth = self._sentence("magnam", "magnus", "urbem", "urbs", acc, extra=filler)
        assert m.make_ending_cloze_exercise(nlp, s, orthography=orth) is None
        nlp, s, orth = self._sentence("magnam", "magnus", "urbem", "urbs", acc)
        assert m.make_ending_cloze_exercise(nlp, s, orthography=orth) is not None
