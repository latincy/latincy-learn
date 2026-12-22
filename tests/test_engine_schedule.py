"""The drill engine's scheduler against latincy_learn.dynamics.

One history of attempts goes through the JavaScript in ``drill_engine.js``
(under Node) and through the Python; the memory states, the due list and the
cards selected next must come out the same. Skipped where Node is absent.
"""
from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from latincy_learn.dynamics import Attempt, LearnerModel, select
from latincy_learn.dynamics.select import _interleave

ENGINE = Path(__file__).parent.parent / "src" / "latincy_learn" / "templates" / "drill_engine.js"
DAY = 86400.0
T0 = 1_800_000_000.0

DRIVER = """
const fs = require("fs");
const store = {};
global.window = { localStorage: {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
  removeItem: k => { delete store[k]; },
} };
if (process.argv[4] === "no-storage") delete global.window.localStorage;
(0, eval)(fs.readFileSync(process.argv[2], "utf8"));
const L = window.LatincyDrills, D = L.dynamics;
const input = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
input.attempts.forEach(a => {
  const model = D.load("k");                       // load and save each time, as mount() does
  D.save("k", D.record(model, a.keys, a.clean, a.mistakes, a.at));
});
const model = D.load("k");
console.log(JSON.stringify({
  state: L.state("k"),
  stored: "k" in store,
  grades: input.grades.map(g => D.grade(g[0], g[1])),
  due: D.due(model, input.now).map(s => s.key),
  picked: D.select(input.items, model, input.n, input.now, input.cap, () => 0).map(i => i.id),
  uncapped: D.select(input.items, model, input.n, input.now, null, () => 0).map(i => i.id),
  orders: input.orders.map(types => D.interleave(types.map((t, i) => ({ type: t, i: i }))).map(x => x.i)),
}));
"""

# (keys, clean, mistakes, days after T0): passes, a lapse, a late return, an
# untracked key (type:) and a key met once only.
HISTORY = [
    (["lemma:rex", "feat:Case=Abl", "type:morph_parse"], True, 0, 0.0),
    (["lemma:puella", "rel:nsubj", "type:dep_click"], False, 1, 0.01),
    (["lemma:rex", "feat:Case=Abl"], True, 0, 1.1),
    (["lemma:puella", "rel:nsubj"], True, 0, 1.2),
    (["form:peperit", "feat:Tense=perfect"], False, 3, 1.25),
    (["lemma:rex", "feat:Case=Abl"], False, 2, 3.5),
    (["lemma:rex"], True, 0, 4.6),
    (["feat:Tense=perfect", "collocation:uis amicitiae"], True, 0, 5.0),
    (["lemma:puella", "function:apposition", "feat:Case=Nom"], True, 0, 9.0),
    (["lemma:mare"], True, 0, 9.5),
]
GRADES = [(True, 0), (False, 0), (False, 1), (False, 2), (False, 3), (True, 1), (False, 7)]
ITEMS = [
    {"id": "a", "type": "morph_parse", "components": ["lemma:rex", "feat:Case=Abl", "type:morph_parse"]},
    {"id": "b", "type": "morph_parse", "components": ["lemma:nauta", "feat:Case=Gen", "type:morph_parse"]},
    {"id": "c", "type": "dep_click", "components": ["lemma:puella", "rel:nsubj", "type:dep_click"]},
    {"id": "d", "type": "mc_cloze", "components": ["form:peperit", "feat:Tense=perfect", "type:mc_cloze"]},
    {"id": "e", "type": "morph_parse", "components": ["lemma:mare", "type:morph_parse"]},
    {"id": "f", "type": "morph_parse", "components": ["lemma:insula", "feat:Case=Acc", "feat:Number=Plur"]},
    {"id": "g", "type": "recall", "components": ["type:recall"]},
    {"id": "h", "type": "dep_click", "components": ["lemma:rex", "rel:obj", "type:dep_click"]},
    {"id": "i", "type": "mc_cloze"},
]
NOW = T0 + 10.0 * DAY
#: Every order of up to 7 cards over 3 types, for the interleaving.
ORDERS = [list(c) for size in range(1, 8) for c in itertools.product("abc", repeat=size)]


def _payload() -> dict:
    return {
        "attempts": [{"keys": k, "clean": c, "mistakes": m, "at": T0 + d * DAY} for k, c, m, d in HISTORY],
        "grades": GRADES, "items": ITEMS, "now": NOW, "n": 4, "cap": 1, "orders": ORDERS,
    }


def _node(tmp_path: Path, *flags: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver, data = tmp_path / "driver.js", tmp_path / "input.json"
    driver.write_text(DRIVER, encoding="utf-8")
    data.write_text(json.dumps(_payload()), encoding="utf-8")
    done = subprocess.run([node, str(driver), str(ENGINE), str(data), *flags],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _python_model() -> LearnerModel:
    model = LearnerModel()
    for keys, clean, mistakes, days in HISTORY:
        model.record(Attempt(item_id="", correct=clean, mistakes=mistakes, at=T0 + days * DAY,
                             components=tuple(keys)))
    return model


#: Ties fall to bank order, as the driver's ``() => 0`` has them do.
NO_SHUFFLE = SimpleNamespace(random=lambda: 0.0)


def test_grade_scale_matches(tmp_path):
    js = _node(tmp_path)
    assert js["grades"] == [Attempt(item_id="", correct=c, mistakes=m).grade for c, m in GRADES]


def test_states_match_after_one_history(tmp_path):
    js = _node(tmp_path)
    assert js["stored"] is True
    assert js["state"] == json.loads(json.dumps(_python_model().to_dict()))


def test_browser_state_loads_in_python(tmp_path):
    js = _node(tmp_path)
    loaded = LearnerModel.from_dict(js["state"])
    assert [s.key for s in loaded.due(NOW)] == js["due"]
    assert js["due"] == [s.key for s in _python_model().due(NOW)]
    assert "type:morph_parse" not in loaded.states     # untracked kinds are not stored


def test_selection_matches(tmp_path):
    js = _node(tmp_path)
    model = _python_model()
    assert js["picked"] == [i["id"] for i in select(ITEMS, model, 4, NOW, max_per_type=1, rng=NO_SHUFFLE)]
    assert js["uncapped"] == [i["id"] for i in select(ITEMS, model, 4, NOW, rng=NO_SHUFFLE)]
    assert js["picked"] != js["uncapped"]              # the cap changed the round
    assert len({i["type"] for i in ITEMS if i["id"] in js["picked"]}) == 4


def test_interleaving_matches(tmp_path):
    js = _node(tmp_path)
    for types, got in zip(ORDERS, js["orders"]):
        want = [x["i"] for x in _interleave([{"type": t, "i": i} for i, t in enumerate(types)])]
        assert got == want, types


def test_state_survives_without_storage(tmp_path):
    js = _node(tmp_path, "no-storage")
    assert js["stored"] is False
    assert js["state"] == json.loads(json.dumps(_python_model().to_dict()))
