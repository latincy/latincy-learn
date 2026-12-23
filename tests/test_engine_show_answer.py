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


#: A paired-words card stores its answers as correct_answer_a / _b (no correct_answer).
PAIR = [{"id": "pair", "type": "semantic_pair_cloze", "bank": "t",
         "display": {"sentence": "______ ______ cano.", "options_a": ["arma", "uina"], "options_b": ["uirum", "deum"],
                     "instruction": "Choose the pair."},
         "correct_answer_a": "arma", "correct_answer_b": "uirum", "components": ["form:pair"]}]


def test_a_paired_card_shows_both_answers(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    # a multiple-choice card has no check button
    driver = DRIVER.replace('const go = buttons("act")[0];', 'const go = buttons("act")[0] || { disabled: true, click() {} };')
    assert driver != DRIVER
    tmp = tmp_path_factory.mktemp("show_answer_pair")
    (tmp / "driver.js").write_text(driver, encoding="utf-8")
    (tmp / "bank.json").write_text(json.dumps(PAIR), encoding="utf-8")
    done = subprocess.run([node, str(tmp / "driver.js"), str(ENGINE), str(tmp / "bank.json")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["pair"]["feedback"] == 'Answer: <span class="key">arma · uirum</span>'


# Study-phase cards: the sentence is shown for some seconds, then hidden and the
# answering controls are built. Here timers wait until flushed, as in a browser.
STUDY_DRIVER = DRIVER.replace(
    "global.setTimeout = f => { f(); return 0; }; global.clearTimeout = () => {};",
    "const timers = new Map(); let tid = 0;\n"
    "global.setTimeout = f => { timers.set(++tid, f); return tid; }; global.clearTimeout = id => { timers.delete(id); };\n"
    "global.flushTimers = () => { for (const [id, f] of [...timers]) { timers.delete(id); f(); } };",
).replace(
    "const go = buttons(\"act\")[0];\n    give.click();",
    "const go = buttons(\"act\")[0] || { disabled: true, click() {} };\n    give.click();\n"
    "    flushTimers();                                   // the study time runs out after Show answer\n"
    "    row.live_controls = c.all().filter(e => [\"BUTTON\", \"TEXTAREA\", \"INPUT\"].includes(e.tagName) && !e.disabled\n"
    "      && e.style.display !== \"none\" && !(e.tagName === \"BUTTON\" && e.textContent === \"Next →\")).length;",
)

STUDY = [
    {"id": "recall", "type": "recall", "bank": "t",
     "display": {"tokens": ["Arma", "uirumque", "cano", "."], "instruction": "Write the sentence from memory.",
                 "study_seconds": 6},
     "words": ["Arma", "uirumque", "cano"], "correct_answer": "Arma uirumque cano", "components": ["form:recall"]},
    {"id": "tiles", "type": "sentence_tiles", "bank": "t",
     "display": {"tokens": ["Arma", "uirumque", "cano", "."], "tiles": ["cano", "Arma", "uirumque"],
                 "instruction": "Tap the words in the author's order.", "study_seconds": 6},
     "words": ["Arma", "uirumque", "cano"], "correct_answer": "Arma uirumque cano", "components": ["form:tiles"]},
]


def test_show_answer_during_study_ends_the_study_phase(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    assert "flushTimers()" in STUDY_DRIVER and "live_controls" in STUDY_DRIVER   # both replacements applied
    tmp = tmp_path_factory.mktemp("show_answer_study")
    (tmp / "driver.js").write_text(STUDY_DRIVER, encoding="utf-8")
    (tmp / "bank.json").write_text(json.dumps(STUDY), encoding="utf-8")
    done = subprocess.run([node, str(tmp / "driver.js"), str(ENGINE), str(tmp / "bank.json")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    for card in ("recall", "tiles"):
        r = out[card]
        assert r["has_button"] and r["live_controls"] == 0, (card, r)   # no answering controls appear later
        assert r["feedback"] == 'Answer: <span class="key">Arma uirumque cano</span>'
        assert r["mistakes"] == 1 and r["log_rows_after_late_click"] == 1
