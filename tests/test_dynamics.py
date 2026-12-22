"""Organizing and tracking: components, attempts, scheduling, selection, metrics."""
import json
import random

from latincy_learn.base import ErrorType, InteractionRecord
from latincy_learn.dynamics import (
    SM2, Attempt, LearnerModel, Leitner, MemoryState, bank_distribution, components,
    coverage, kind_of, performance, read_engine_csv, select,
)
from latincy_learn.dynamics.metrics import evenness
from latincy_learn.dynamics.schedule import DAY

PARSE = {"id": "morph_parse_001", "type": "morph_parse",
         "expected_morph": {"Person": "3", "Tense": "perfect", "Mood": "Ind"},
         "metadata": {"target_lemma": "Perduco", "target_pos": "VERB"}}
TRANSFORM = {"id": "transform_001", "type": "transform",
             "metadata": {"feature": "Tense", "from": "Imp", "to": "Past", "lemma": "habeo"}}
CLICK = {"id": "dep_click_001", "type": "dep_click", "metadata": {"deprel": "obj", "prompt_lemma": "habeo"}}
CONTRAST = {"id": "double_cloze_001", "type": "double_cloze",
            "metadata": {"contrast_feature": "Case", "lemma_a": "rex", "lemma_b": "filia",
                         "morph_a": {"Case": "Nom", "Number": "Sing"}, "morph_b": {"Case": "Acc", "Number": "Sing"}}}
MATCH = {"id": "column_match_001", "type": "column_match",
         "pairs": [{"form": "rex", "lemma": "king"}, {"form": "Filiam", "lemma": "daughter"}]}
BANK = [PARSE, TRANSFORM, CLICK, CONTRAST, MATCH]


class TestComponents:
    def test_reads_lemma_features_and_type(self):
        assert components(PARSE) == ("lemma:perduco", "feat:Person=3", "feat:Tense=perfect",
                                     "feat:Mood=Ind", "type:morph_parse")

    def test_tense_is_named_one_way_across_cards(self):
        # transform stores the generator's "Past"; the parse card stores "perfect"
        assert "feat:Tense=perfect" in components(TRANSFORM)
        assert "feat:Tense=perfect" in components(PARSE)

    def test_relation_contrast_and_match(self):
        assert components(CLICK) == ("rel:obj", "type:dep_click")
        assert components(CONTRAST)[:4] == ("lemma:rex", "lemma:filia", "feat:Case=Nom", "feat:Case=Acc")
        # a match card's right-hand side may be a gloss: only the form is claimed
        assert components(MATCH) == ("form:rex", "form:filiam", "type:column_match")

    def test_a_producer_can_declare_them(self):
        item = {"id": "x", "type": "custom", "components": ["skill:scansion"]}
        assert components(item) == ("skill:scansion", "type:custom")
        assert kind_of("skill:scansion") == "skill"


class TestAttempt:
    def test_from_engine_row_and_csv(self):
        bank = {i["id"]: i for i in BANK}
        row = {"t": "2026-11-24T18:58:24.473Z", "source": "perseus", "id": "morph_parse_001",
               "type": "morph_parse", "clean": False, "mistakes": 2, "ms": 4100}
        a = Attempt.from_engine_row(row, bank, learner="s1")
        assert (a.correct, a.mistakes, a.grade, a.learner, a.source) == (False, 2, 2, "s1", "perseus")
        assert a.at > 1.7e9 and "feat:Tense=perfect" in a.components
        text = "t,source,id,type,clean,mistakes,ms\n2026-11-24T18:58:24.473Z,,dep_click_001,dep_click,true,0,900\n"
        (b,) = read_engine_csv(text, bank)
        assert b.correct is True and b.grade == 5 and b.components == ("rel:obj", "type:dep_click")

    def test_from_interaction_record(self):
        rec = InteractionRecord(session_id="s1", exercise_type="mc_cloze", correct=False,
                                error_type=ErrorType.WRONG_CASE, response_time_ms=1200.0, timestamp=100.0)
        a = Attempt.from_record(rec)
        assert (a.correct, a.mistakes, a.error, a.grade, a.at) == (False, 1, "wrong_case", 3, 100.0)

    def test_grades(self):
        assert [Attempt("x", correct=c, mistakes=m).grade for c, m in
                [(True, 0), (False, 1), (False, 2), (False, 5), (False, 0)]] == [5, 3, 2, 1, 1]


class TestSchedulers:
    def test_leitner_climbs_and_falls(self):
        s, now = MemoryState("lemma:rex"), 0.0
        for expected_box, interval in [(1, 2), (2, 4), (3, 8)]:
            s = Leitner().update(s, 5, now)
            assert (s.box, s.interval, s.due) == (expected_box, interval, now + interval * DAY)
        s = Leitner().update(s, 3, now)             # one mistake: back to the first box
        assert (s.box, s.interval, s.reps, s.lapses, s.seen) == (0, 1, 0, 1, 4)
        top = MemoryState("k", box=4)
        assert Leitner().update(top, 5, 0.0).box == 4

    def test_sm2_reference_intervals(self):
        s = MemoryState("lemma:rex")
        s = SM2().update(s, 5, 0.0); assert (s.reps, s.interval, s.ease) == (1, 1.0, 2.6)
        s = SM2().update(s, 5, 0.0); assert (s.reps, s.interval, s.ease) == (2, 6.0, 2.7)
        s = SM2().update(s, 4, 0.0); assert (s.reps, s.interval, s.ease) == (3, 16.2, 2.7)
        s = SM2().update(s, 2, 0.0); assert (s.reps, s.interval, s.lapses) == (0, 1.0, 1)
        assert s.ease == 2.7                           # a failed grade leaves ease alone
        low = MemoryState("k", ease=1.3)
        assert SM2().update(low, 3, 0.0).ease == 1.3   # never below the floor
        assert SM2().update(low, 0, 0.0).ease == 1.3
        assert SM2(min_ease=2.0).update(MemoryState("k", ease=1.5), 0, 0.0).ease == 2.0


class TestLearnerModel:
    def test_records_tracked_kinds_only(self):
        model = LearnerModel()
        a = Attempt("morph_parse_001", "morph_parse", True, at=1000.0, components=components(PARSE))
        moved = model.record(a)
        assert {s.key for s in moved} == {"lemma:perduco", "feat:Person=3", "feat:Tense=perfect", "feat:Mood=Ind"}
        assert "type:morph_parse" not in model.states and model.is_new("lemma:rex")
        assert model.due(1000.0) == [] and len(model.due(1000.0 + 2 * DAY)) == 4

    def test_tracks_items_when_asked(self):
        model = LearnerModel(SM2(), kinds=None)
        model.record(Attempt("x", correct=True, at=0.0), keys=["item:x"])
        assert model.states["item:x"].interval == 1.0

    def test_round_trips_through_json(self):
        model = LearnerModel(SM2()).record_all(
            [Attempt("b", "t", False, 2, at=50.0, components=("lemma:rex",)),
             Attempt("a", "t", True, at=10.0, components=("lemma:rex", "feat:Case=Abl"))])
        again = LearnerModel.from_dict(json.loads(json.dumps(model.to_dict())))
        assert again.states == model.states and isinstance(again.scheduler, SM2)
        assert model.states["lemma:rex"].seen == 2 and model.states["lemma:rex"].last == 50.0


class TestSelect:
    def test_due_first_then_new_with_a_type_cap(self):
        model = LearnerModel()
        model.record(Attempt("dep_click_001", "dep_click", False, 1, at=0.0, components=components(CLICK)))
        now = 3 * DAY                                       # rel:obj is overdue
        picked = select(BANK, model, 3, now, rng=random.Random(0))
        assert picked[0]["id"] == "dep_click_001" and len(picked) == 3
        many = [dict(PARSE, id=f"p{i}") for i in range(5)] + [CLICK]
        capped = select(many, model, 4, now, max_per_type=2, rng=random.Random(0))
        assert sum(i["type"] == "morph_parse" for i in capped) == 2 and len(capped) == 3

    def test_neighbors_differ_when_they_can(self):
        items = [dict(PARSE, id="p1"), dict(PARSE, id="p2"), CLICK]
        types = [i["type"] for i in select(items, LearnerModel(), 3, 0.0, rng=random.Random(1))]
        assert types == ["morph_parse", "dep_click", "morph_parse"]


class TestMetrics:
    def test_bank_distribution(self):
        d = bank_distribution(BANK)
        assert d["n"] == 5 and d["by_type"]["morph_parse"] == 1
        assert d["by_family"] == {"morphology": 3, "syntax": 1, "vocabulary": 1}
        assert d["by_component"]["feat"]["Tense=perfect"] == 2
        assert d["evenness"]["type"] == 1.0 and 0 < d["evenness"]["family"] < 1

    def test_evenness_bounds(self):
        assert evenness({"a": 5, "b": 5}) == 1.0 and evenness({"a": 9}) == 0.0 and evenness({}) == 0.0

    def test_coverage_against_a_passage(self):
        universe = ["lemma:rex", "lemma:perduco", "lemma:arca", "feat:Case=Abl", "feat:Case=Acc"]
        c = coverage(BANK, universe)
        assert c["lemma"] == {"covered": 2, "total": 3, "missing": ["arca"], "share": 0.6667}
        assert c["feat"]["missing"] == ["Case=Abl"]

    def test_performance(self):
        attempts = [Attempt("a", "morph_parse", True, 0, 1000, components=("feat:Tense=perfect", "type:morph_parse")),
                    Attempt("b", "morph_parse", False, 2, 3000, error="wrong_tense", components=("feat:Tense=perfect",)),
                    Attempt("c", "dep_click", True, 0, 500, components=("rel:obj",))]
        p = performance(attempts)
        assert (p["n"], p["clean"], p["median_ms"]) == (3, 0.6667, 1000)
        assert p["by_type"]["morph_parse"] == {"n": 2, "clean": 0.5, "mistakes": 1.0, "median_ms": 2000.0}
        assert p["by_component"]["feat:Tense=perfect"]["n"] == 2 and "type:morph_parse" not in p["by_component"]
        assert p["by_error"] == {"wrong_tense": 1} and performance([])["n"] == 0


def test_stays_clear_of_deploy_code():
    """Organizing and tracking import no interface, server or model code."""
    import subprocess
    import sys

    code = ("import sys, latincy_learn.dynamics as d; "
            "bad = [m for m in sys.modules if m.startswith(('latincy_learn.site', 'latincy_learn.api', "
            "'latincy_learn.cli', 'spacy', 'fastapi'))]; print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_interleave_leaves_no_neighbors_of_one_type_when_an_order_exists():
    import itertools

    from latincy_learn.dynamics.select import _interleave

    for size in range(1, 8):
        for combo in itertools.product("abc", repeat=size):
            got = _interleave([{"type": t, "i": i} for i, t in enumerate(combo)])
            types = [x["type"] for x in got]
            assert sorted(x["i"] for x in got) == list(range(size))
            for t in "abc":                                   # rank is kept within a type
                ranks = [x["i"] for x in got if x["type"] == t]
                assert ranks == sorted(ranks)
            if max(combo.count(t) for t in "abc") <= (size + 1) // 2:
                assert all(a != b for a, b in zip(types, types[1:])), combo


def test_stamp_states_the_keys_and_serialized_banks_carry_them():
    from latincy_learn.bank import serialize_exercises
    from latincy_learn.dynamics import components, stamp
    from latincy_learn.exercises.cloze import ClozeExercise
    from tests.conftest import make_mock_nlp

    item = {"id": "x", "type": "morph_parse", "metadata": {"target_lemma": "Rex"}, "expected_morph": {"Case": "Abl"}}
    want = list(components(item))
    assert stamp([item])[0]["components"] == want == ["lemma:rex", "feat:Case=Abl", "type:morph_parse"]
    assert list(components(item)) == want                     # stamping twice changes nothing

    ex = ClozeExercise(nlp=make_mock_nlp())
    ex.prepare(sentence="Gallia est omnis divisa", target_idx=0, distractors=["Roma", "Italia", "Hispania"])
    out = serialize_exercises([ex])[0]
    assert out["components"] == list(components({k: v for k, v in out.items() if k != "components"}))
    assert out["components"][0].startswith("lemma:") and out["components"][-1] == "type:cloze_mc"
