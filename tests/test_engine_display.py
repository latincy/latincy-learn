"""The drill engine's display pass, under Node with a minimal DOM.

A split enclitic (``display.glue``) joins its word: in a sentence, and on the
word's button in a click card, where it is no button of its own unless it is
an answer. A typed blank shows its cue; a typed grid takes the spellings
``accepted_cells`` lists. Skipped where Node is absent.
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
  toggle(c, on) { if (on) this.s.add(c); else this.s.delete(c); } }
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
  all() { return this.children.flatMap(c => [c, ...c.all()]); }
  querySelectorAll(sel) { const cls = sel.replace(/^[a-z]*\./, ""); return this.all().filter(e => sel.includes(".") ? e.classList.contains(cls) : e.tagName === sel.toUpperCase()); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
global.window = { scrollTo() {}, localStorage: { getItem: () => null, setItem() {}, removeItem() {} } };
global.document = { createElement: t => new El(t), body: new El("body") };
global.setTimeout = f => { f(); return 0; }; global.clearTimeout = () => {};
Math.random = () => 0;
(0, eval)(fs.readFileSync(process.argv[2], "utf8"));
const L = window.LatincyDrills;
const cards = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = {};
for (const [name, card] of Object.entries(cards)) {
  const slot = new El("div");
  L.mount(slot, [card], {});
  const c = slot.children[0];
  const buttons = c.all().filter(e => e.tagName === "BUTTON" && e.classList.contains("word"));
  const res = {
    words: buttons.map(b => [b.dataset.i, b.innerHTML]),
    sentences: c.all().filter(e => e.classList.contains("sentence")).map(e => e.innerHTML),
  };
  if (name === "grid") {
    const inputs = c.all().filter(e => e.tagName === "INPUT");   // in row order: Nom, Gen
    res.inputs = inputs.length;
    inputs[0].value = "consilium"; inputs[1].value = "consili";
    c.all().find(e => e.tagName === "BUTTON" && e.classList.contains("act")).click();
    res.graded = inputs.map(i => i.classList.contains("ok"));
    res.feedback = c.all().filter(e => e.classList.contains("feedback")).map(e => e.textContent);
  }
  out[name] = res;
}
console.log(JSON.stringify(out));
"""

_TOKENS = ["Arma", "virum", "que", "cano", "."]
CARDS = {
    "click": {"id": "dep_click_1", "type": "dep_click",
              "display": {"tokens": _TOKENS, "glue": [2], "prompt_index": 3, "relation": "obj",
                           "instruction": "Find the object of cano."},
              "correct_index": 1, "components": []},
    "click_keyed": {"id": "dep_click_2", "type": "dep_click",
                    "display": {"tokens": _TOKENS, "glue": [2], "prompt_index": 3, "relation": "cc",
                                "instruction": "?"},
                    "correct_index": 2, "components": []},
    "pick": {"id": "case_function_1", "type": "case_function",
             "display": {"tokens": _TOKENS, "glue": [2], "target_index": 1,
                         "options": ["subject", "direct object"], "instruction": "?"},
             "correct_answer": "direct object", "components": []},
    "cue": {"id": "free_response_1", "type": "free_response_cloze",
            "display": {"sentence": "Gallia est omnis ______ in partes tres.", "instruction": "Type the missing word.",
                        "cue": {"kind": "lemma", "text": "divido"}},
            "correct_answer": "divisa", "components": []},
    "grid": {"id": "decline_typed_1", "type": "decline_typed",
             "display": {"mode": "type", "lemma": "consilium", "row_feature": "Case", "rows": ["Nom", "Gen"],
                         "col_feature": "Number", "cols": ["Sing"], "cells": ["Gen|Sing", "Nom|Sing"],
                         "chips": [], "attested": [], "fixed": {}, "instruction": "?"},
             "answer_cells": {"Nom|Sing": "consilium", "Gen|Sing": "consilii"},
             "accepted_cells": {"Gen|Sing": ["consili"]}, "components": []},
}


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    tmp = tmp_path_factory.mktemp("display")
    (tmp / "driver.js").write_text(DRIVER, encoding="utf-8")
    (tmp / "cards.json").write_text(json.dumps(CARDS), encoding="utf-8")
    done = subprocess.run([node, str(tmp / "driver.js"), str(ENGINE), str(tmp / "cards.json")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_glued_enclitic_rides_on_its_words_button(run):
    assert run["click"]["words"] == [[0, "Arma"], [1, "virumque"], [3, "cano"]]


def test_glued_enclitic_that_is_an_answer_is_a_button(run):
    assert [w for _, w in run["click_keyed"]["words"]] == ["Arma", "virum", "que", "cano"]


def test_sentence_attaches_the_enclitic(run):
    assert run["pick"]["sentences"] == ['Arma <span class="target">virum</span>que cano.']


def test_typed_blank_shows_its_cue(run):
    assert run["cue"]["sentences"] == ['Gallia est omnis <span class="blank"></span> (divido) in partes tres.']


def test_typed_grid_takes_accepted_spellings(run):
    assert run["grid"]["inputs"] == 2
    assert run["grid"]["graded"] == [True, True]
    assert run["grid"]["feedback"][-1] == "Correct!"
