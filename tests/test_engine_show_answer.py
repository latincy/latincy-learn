"""The drill engine's "Show answer" control, under Node with a minimal DOM.

A learner who cannot answer a card (a typo in a typed answer otherwise loops
on "try again") shows the answer: the card finishes, the answer is shown in
the learner's terms, Next is offered, and the attempt is logged as not clean.
Paradigm grids keep their own "show answer key" and get no button. Skipped
where Node is absent.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ENGINE = Path(__file__).parent.parent / "src" / "latincy_learn" / "templates" / "drill_engine.js"

DRIVER = r"""
const fs = require("fs");
class CL { constructor() { this.s = new Set(); } add(...c) { c.forEach(x => this.s.add(x)); }
  remove(...c) { c.forEach(x => this.s.delete(x)); } contains(c) { return this.s.has(c); }
  toggle(c, on) { on ? this.add(c) : this.remove(c); } }
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.classList = new CL();
    this.dataset = {}; this.style = {}; this._html = ""; this.parent = null; this.disabled = false; this.value = ""; }
  set className(v) { this.classList = new CL(); String(v || "").split(/\s+/).filter(Boolean).forEach(c => this.classList.add(c)); }
  get className() { return [...this.classList.s].join(" "); }
  set innerHTML(v) { this._html = String(v); this.children = []; } get innerHTML() { return this._html; }
  set textContent(v) { this._html = String(v); this.children = []; } get textContent() { return this._html; }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  append(...cs) { cs.forEach(c => this.appendChild(c)); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(x => x !== this); this.parent = null; }
  setAttribute() {} removeAttribute() {} focus() {} click() { if (this.onclick) this.onclick({}); }
  addEventListener(ev, f) { if (ev === "keydown") this.onkeydown = f; }
  all() { return this.children.flatMap(c => [c, ...c.all()]); }
  querySelectorAll(sel) { return this.all().filter(e => sel.split(/,\s*/).some(s => s.includes(".")
    ? e.classList.contains(s.replace(/^[a-z]*\./, "")) : e.tagName === s.toUpperCase())); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
const store = {};
global.window = { scrollTo() {}, localStorage: { getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; } } };
global.document = { createElement: t => new El(t), body: new El("body") };
global.setTimeout = f => { f(); return 0; }; global.clearTimeout = () => {};
Math.random = () => 0;
(0, eval)(fs.readFileSync(process.argv[2], "utf8"));
const L = window.LatincyDrills;
const bank = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const slot = new El("div");
L.mount(slot, bank, { schedule: false });

const card = () => slot.children[0];
const buttons = cls => card().all().filter(e => e.tagName === "BUTTON" && e.classList.contains(cls));
const out = {};
for (let n = 0; n < bank.length; n++) {
  const c = card();
  const give = buttons("give-up")[0];
  const row = { has_button: Boolean(give), reveal: c.all().some(e => e.classList.contains("reveal")) };
  if (!give) { out[bank[0].id] = row; break; }   // the paradigm bank: one card, nothing to click
  {
    const go = buttons("act")[0];
    give.click();
    const fb = c.all().find(e => e.classList.contains("feedback"));
    const log = L.log();
    row.id = log[log.length - 1].id;
    row.clean = log[log.length - 1].clean;
    row.mistakes = log[log.length - 1].mistakes;
    row.feedback = fb ? fb.innerHTML : null;
    row.button_gone = buttons("give-up").length === 0;
    row.check_disabled = go.disabled;
    row.next = buttons("act").some(b => b.textContent === "Next →");
    go.disabled = false; go.click();                 // a late click cannot finish the card again
    row.log_rows_after_late_click = L.log().filter(r => r.id === row.id).length;
    out[row.id] = row;
    buttons("act").find(b => b.textContent === "Next →").click();
  }
}
console.log(JSON.stringify(out));
"""


def _typed(id_: str, **extra) -> dict:
    return {"id": id_, "type": "free_response", "bank": "t",
            "display": {"sentence": "Arma ______ cano.", "instruction": "Type the missing word."},
            "correct_answer": "uirumque", "components": [f"form:{id_}"], **extra}


BANK = [
    _typed("plain"),
    _typed("double", correct_answer="Perseus|Iouis"),
    _typed("morph", expected_morph={"Tense": "Fut", "Aspect": "Perf", "Number": "Sing"}),
    _typed("pairs", pairs=[{"form": "uirum", "lemma": "man"}, {"form": "cano", "lemma": "sing"}]),
]


#: A declension grid: it has its own "show answer key", so no button.
PARADIGM = [{"id": "grid", "type": "decline_typed", "bank": "t",
             "display": {"lemma": "uir", "rows": ["Nom", "Acc"], "cols": ["Sing"], "attested": ["Nom|Sing"],
                         "row_feature": "Case", "col_feature": "Number", "mode": "type",
                         "instruction": "Type the declension."},
             "answer_cells": {"Nom|Sing": "uir", "Acc|Sing": "uirum"}, "components": ["lemma:uir"]}]


def _drive(tmp_path_factory, bank: list[dict]) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    tmp = tmp_path_factory.mktemp("show_answer")
    (tmp / "driver.js").write_text(DRIVER, encoding="utf-8")
    (tmp / "bank.json").write_text(json.dumps(bank), encoding="utf-8")
    done = subprocess.run([node, str(tmp / "driver.js"), str(ENGINE), str(tmp / "bank.json")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    return _drive(tmp_path_factory, BANK)


def test_a_paradigm_grid_keeps_its_own_key_and_gets_no_button(tmp_path_factory):
    grid = _drive(tmp_path_factory, PARADIGM)["grid"]
    assert grid == {"has_button": False, "reveal": True}


def test_every_card_offers_the_button(run):
    assert set(run) == {"plain", "double", "morph", "pairs"}
    assert all(r["has_button"] for r in run.values())


def test_showing_the_answer_finishes_the_card(run):
    for r in run.values():
        assert r["button_gone"] and r["next"] and r["check_disabled"]


def test_a_shown_answer_is_logged_as_a_mistake(run):
    for r in run.values():
        assert r["clean"] is False and r["mistakes"] == 1


def test_a_late_click_does_not_finish_the_card_again(run):
    assert all(r["log_rows_after_late_click"] == 1 for r in run.values())


@pytest.mark.parametrize("card, shown", [
    ("plain", "uirumque"),
    ("double", "Perseus · Iouis"),
    ("morph", "Tense: future perfect, Number: Sing"),
    ("pairs", "uirum = man · cano = sing"),
])
def test_the_answer_is_shown_in_the_learners_terms(run, card, shown):
    assert run[card]["feedback"] == f'Answer: <span class="key">{shown}</span>'
