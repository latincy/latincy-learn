"""Macronized display, with a stand-in macronizer (context-sensitive)."""
from __future__ import annotations

import re

from latincy_learn.macrons import Macrons, _read_tokens, macronize_bank, strip_macrons

LONG = {"rex": "rēx", "timebat": "timēbat", "insula": "īnsula", "vivebat": "vīvēbat", "a": "ā", "eo": "eō"}


def fake(text: str) -> str:
    """Macronize word by word; 'puella' is long only after 'cum' (ablative)."""
    words = text.split(" ")
    out = []
    for i, w in enumerate(words):
        if w == "puella" and i and words[i - 1] == "cum":
            out.append("puellā")
        else:
            out.append(LONG.get(w, w))
    return " ".join(out)


def test_read_tokens_and_strip():
    assert strip_macrons("rēx īnsulā") == "rex insula"
    assert _read_tokens(["rex", ",", "timebat"], "rēx , timēbat") == ["rēx", ",", "timēbat"]
    assert _read_tokens(["rex"], "regis") is None          # drifted: not used


def test_context_decides_the_reading():
    m = Macrons(["puella venit .", "cum puella venit ."], fake)
    assert m.contexts[0]["puella"] == "puella" and m.contexts[1]["puella"] == "puellā"
    ex = {"type": "cloze_mc", "display": {"sentence": "cum puella venit ."}, "correct_answer": "puella"}
    assert m.apply(ex)["correct_answer"] == "puellā"       # read from its own sentence


def test_apply_only_touches_latin():
    m = Macrons(["Perseus , quem rex timebat , in insula vivebat ."], fake)
    cloze = {"type": "cloze_mc", "display": {"sentence": "Perseus , quem _____ timebat .",
             "options": ["rex", "regem"], "instruction": "Choose a word."}, "correct_answer": "rex"}
    out = m.apply(cloze)
    assert out["display"]["sentence"] == "Perseus , quem _____ timēbat ."
    assert out["display"]["options"] == ["rēx", "regem"] and out["correct_answer"] == "rēx"
    assert out["display"]["instruction"] == "Choose a word."
    assert cloze["correct_answer"] == "rex"                 # input untouched
    labels = {"type": "case_function", "display": {"tokens": ["a", "rex"], "options": ["object of a preposition"]},
              "correct_answer": "object of a preposition"}
    out = m.apply(labels)
    assert out["display"]["options"] == ["object of a preposition"]
    assert out["correct_answer"] == "object of a preposition"
    english = {"type": "free_translation", "display": {"sentence": "rex timebat"}, "correct_answer": "a king"}
    assert m.apply(english)["correct_answer"] == "a king"
    chart = {"type": "paradigm_sort", "display": {"chips": ["rex"]}, "answer_cells": {"Nom|Sing": "rex"}}
    assert m.apply(chart) is chart                           # charts are left whole


def test_rewritten_sentence_read_in_its_own_context():
    m = Macrons(["saxum , quo obstructa erat , amouit ."], fake)
    ex = {"type": "relative_rewrite", "display": {"tokens": ["saxum", "amouit", "et", "eo", "obstructa", "erat", "."]},
          "correct_answer": "saxum, quo obstructa erat, amouit."}
    assert "eō" in m.apply(ex)["display"]["tokens"]


def test_bank_unchanged_without_macronizer(monkeypatch):
    from latincy_learn import macrons

    monkeypatch.setattr(macrons, "default_macronizer", lambda: None)
    bank = [{"type": "cloze_mc", "display": {"sentence": "rex"}, "correct_answer": "rex"}]
    assert macronize_bank(bank, ["rex"]) is bank
    assert macronize_bank(bank, ["rex"], macronize=fake)[0]["correct_answer"] == "rēx"


def test_capitalized_form_keeps_its_capital():
    m = Macrons(["rex timebat ."], fake)
    assert m.word("Rex") == "Rēx" and re.fullmatch(r"\w+", m.word("Rex"))
