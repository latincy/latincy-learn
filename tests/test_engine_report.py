"""The drill engine's Report control, under Node with a minimal DOM.

A learner reports one card after answering it and one before; the third is
answered cleanly. The reports reach the log and the CSV; the reported
attempt leaves the score, the summary and the schedule; reported cards leave
later rounds; the Python CSV readers agree. Skipped where Node is absent.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from latincy_learn.dynamics import read_engine_csv, read_engine_reports

ENGINE = Path(__file__).parent.parent / "src" / "latincy_learn" / "templates" / "drill_engine.js"

DRIVER = r"""
const fs = require("fs");
class CL { constructor() { this.s = new Set(); } add(...c) { c.forEach(x => this.s.add(x)); }
  remove(...c) { c.forEach(x => this.s.delete(x)); } contains(c) { return this.s.has(c); } }
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.classList = new CL();
    this.dataset = {}; this.style = {}; this._html = ""; this.parent = null; this.disabled = false; }
  set className(v) { this.classList = new CL(); String(v || "").split(/\s+/).filter(Boolean).forEach(c => this.classList.add(c)); }
  get className() { return [...this.classList.s].join(" "); }
  set innerHTML(v) { this._html = String(v); this.children = []; } get innerHTML() { return this._html; }
  set textContent(v) { this._html = String(v); this.children = []; } get textContent() { return this._html; }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(x => x !== this); this.parent = null; }
  setAttribute() {} removeAttribute() {} focus() {} click() { if (this.onclick) this.onclick({}); }
  all() { return this.children.flatMap(c => [c, ...c.all()]); }
  querySelectorAll(sel) { const cls = sel.replace(/^[a-z]*\./, ""); return this.all().filter(e => sel.includes(".") ? e.classList.contains(cls) : e.tagName === sel.toUpperCase()); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
const store = {};
global.window = { scrollTo() {}, localStorage: { getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; } } };
global.document = { createElement: t => new El(t), body: new El("body") };
global.setTimeout = f => { f(); return 0; }; global.clearTimeout = () => {};
let clock = 1.8e12; Date.now = () => clock; Math.random = () => 0;
(0, eval)(fs.readFileSync(process.argv[2], "utf8"));
const L = window.LatincyDrills;
const bank = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const slot = new El("div"), report = new El("button");
const hooked = []; const off = L.onRecord(r => hooked.push(r));
L.onRecord(() => { throw new Error("a broken hook"); });   // must not stop the drills
L.mount(slot, bank, { schedule: true, source: "t-perseus", reportEl: report });

const card = () => slot.children[0];
const buttons = cls => card().all().filter(e => e.tagName === "BUTTON" && e.classList.contains(cls));
const answer = () => buttons("opt").find(b => b.dataset.i === 0).click();   // every card's answer is word 0
const next = () => buttons("act")[0].click();
const toCard = () => { do next(); while (!buttons("opt").length); };   // the next card to answer
const fileAs = what => { report.click(); buttons("ghost").find(b => b.dataset.report === what).click(); };
const out = {};

answer(); fileAs("answer");                       // card 1: answered cleanly, then reported
out.after_first = { state: L.state().states.length, summary: L.summary(), thanks: card().children[0].textContent };
next();
report.click(); out.panel = buttons("ghost").map(b => [b.dataset.report, b.textContent]);
out.panel_prompt = card().querySelector(".report-prompt").textContent;
report.click(); out.toggled_shut = !card().querySelector(".report-panel");
fileAs("question");                               // card 2: reported unanswered
next();
answer(); next();                                 // card 3: clean
out.score = card().querySelector(".done-score").textContent;
next();                                           // start over
out.second_round = card() && card().querySelector(".done-score") ? [] : null;
const seen = [];
while (!card().querySelector(".done-score")) { answer(); seen.push(L.log().slice(-1)[0].id); next(); }
out.second_round = seen;
out.log = L.log();
out.csv = L.toCSV(L.log());
out.summary = L.summary();
out.hooked = hooked.slice(); off(); toCard(); answer();      // the hook no longer runs
out.hooked_after_off = hooked.length;
out.state_version = L.state().version;
const mem = {}; L.useStore({ getItem: k => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = v; },
                             removeItem: k => { delete mem[k]; } });
out.other_store_log = L.log().length; toCard(); answer();
out.other_store_after = L.log().length; out.mem_keys = Object.keys(mem);
L.useStore(null); out.back_to_local = L.log().length;
console.log(JSON.stringify(out));
"""


def _card(i: int) -> dict:
    return {"id": f"dep_click_00{i}", "type": "dep_click", "bank": "perseus",
            "display": {"tokens": [f"uir{i}", "uenit", "."], "prompt_index": 1, "relation": "nsubj",
                        "instruction": "Find the subject of uenit."},
            "correct_index": 0, "components": [f"lemma:uir{i}", "rel:nsubj", "type:dep_click"]}


BANK = [_card(i) for i in (1, 2, 3)]


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    tmp = tmp_path_factory.mktemp("report")
    (tmp / "driver.js").write_text(DRIVER, encoding="utf-8")
    (tmp / "bank.json").write_text(json.dumps(BANK), encoding="utf-8")
    done = subprocess.run([node, str(tmp / "driver.js"), str(ENGINE), str(tmp / "bank.json")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _reports(run: dict) -> list[dict]:
    return [r for r in run["log"] if r.get("report")]


def test_panel_offers_three_choices_and_toggles(run):
    assert run["panel"] == [["question", "the question"], ["answer", "the answer"], ["both", "both"]]
    assert run["toggled_shut"] is True


def test_reports_are_logged_with_bank_id_and_latin(run):
    reports = _reports(run)
    assert [r["report"] for r in reports] == ["answer", "question"]
    assert all(r["bank"] == "perseus" and r["source"] == "t-perseus" for r in reports)
    assert {r["text"] for r in reports} <= {"uir1 uenit .", "uir2 uenit .", "uir3 uenit ."}
    assert len({r["id"] for r in reports}) == 2


def test_answered_then_reported_card_leaves_schedule_and_summary(run):
    assert run["after_first"]["state"] == 0          # the clean answer's boxes were rolled back
    assert run["after_first"]["summary"] == {}


def test_score_counts_only_unreported_cards(run):
    assert run["score"] == "1 / 1"


def test_reported_cards_leave_later_rounds(run):
    reported = {r["id"] for r in _reports(run)}
    assert run["second_round"] and not reported & set(run["second_round"])
    assert run["summary"]["dep_click"]["n"] == 1 + len(run["second_round"])


def test_python_reads_the_csv_as_the_browser_does(run):
    text = run["csv"]
    assert text.splitlines()[0] == "t,source,bank,id,stem,type,clean,mistakes,ms,report,text,v"
    attempts = read_engine_csv(text, {i["id"]: i for i in BANK})
    assert len(attempts) == run["summary"]["dep_click"]["n"]
    assert [(r["id"], r["report"]) for r in read_engine_reports(text)] == \
        [(r["id"], r["report"]) for r in _reports(run)]


def test_panel_prompt_and_thanks_are_shown(run):
    assert run["panel_prompt"].strip() and run["after_first"]["thanks"].strip()


def test_on_record_sees_every_kept_row_and_a_broken_hook_is_harmless(run):
    assert run["hooked"] == run["log"]                    # attempts and reports, as kept
    assert all(r["v"] == 1 for r in run["log"])
    assert run["hooked_after_off"] == len(run["hooked"])  # off() removed the hook


def test_state_carries_its_version(run):
    from latincy_learn.dynamics import LearnerModel
    assert run["state_version"] == 1 == LearnerModel().to_dict()["version"]


def test_use_store_moves_log_and_state_to_the_host_store(run):
    assert run["other_store_log"] == 0 and run["other_store_after"] >= 1
    assert set(run["mem_keys"]) == {"latincy-drills-log", "latincy-drills-state"}
    assert run["back_to_local"] == len(run["log"]) + 1    # the answer made before the swap



STEM_DRIVER_TAIL = r"""
const slot = new El("div"), report = new El("button");
store["latincy-drills-log"] = JSON.stringify([
  { t: "2026-11-25T10:00:00.000Z", bank: "perseus", id: "dep_click_aaaaaaaa", stem: "dep_click_s1",
    type: "dep_click", report: "question", v: 1 }]);
L.mount(slot, bank, { source: "t-perseus", reportEl: report });
const card = () => slot.children[0];
const buttons = cls => card().all().filter(e => e.tagName === "BUTTON" && e.classList.contains(cls));
const seen = [];
while (!card().querySelector(".done-score")) {
  buttons("opt").find(b => b.dataset.i === 0).click(); seen.push(L.log().slice(-1)[0]); buttons("act")[0].click();
}
console.log(JSON.stringify({ seen: seen, csv: L.toCSV(L.log()) }));
"""


def test_a_report_reaches_every_card_of_its_stem(tmp_path):
    """Reported in one draw, a stem's other draws (another id, a regenerated
    bank) leave the rounds too; a different stem stays. Python agrees."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    bank = [{**_card(1), "id": "dep_click_bbbbbbbb", "stem": "dep_click_s1", "bank": "api:perseus"},
            {**_card(2), "id": "dep_click_cccccccc", "stem": "dep_click_s1"},
            {**_card(3), "id": "dep_click_dddddddd", "stem": "dep_click_s2"}]
    (tmp_path / "driver.js").write_text(DRIVER.split("const slot")[0] + STEM_DRIVER_TAIL, encoding="utf-8")
    (tmp_path / "bank.json").write_text(json.dumps(bank), encoding="utf-8")
    done = subprocess.run([node, str(tmp_path / "driver.js"), str(ENGINE), str(tmp_path / "bank.json")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert [(r["id"], r["stem"]) for r in out["seen"]] == [("dep_click_dddddddd", "dep_click_s2")]
    attempts = read_engine_csv(out["csv"])
    assert [(a.item_id, a.stem) for a in attempts] == [("dep_click_dddddddd", "dep_click_s2")]
    assert read_engine_reports(out["csv"])[0]["stem"] == "dep_click_s1"
