"""collocation_pair: both words of a viewer-marked collocation, blanked."""
from __future__ import annotations

from latincy_learn.data.substrate import bank_from_substrate, read_machine
from latincy_learn.generation import available_types

# s0 "Cato de re publica dixit ." (res publica marked) ; s1 "Cato rem bonam et vitam amabat ."
ROWS = [
    [("Cato", "Cato", "PROPN", "Case=Nom|Gender=Masc|Number=Sing"),
     ("de", "de", "ADP", ""),
     ("re", "res", "NOUN", "Case=Abl|Gender=Fem|Number=Sing"),
     ("publica", "publicus", "ADJ", "Case=Abl|Gender=Fem|Number=Sing"),
     ("dixit", "dico", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin"),
     (".", ".", "PUNCT", "")],
    [("Cato", "Cato", "PROPN", "Case=Nom|Gender=Masc|Number=Sing"),
     ("vita", "vita", "NOUN", "Case=Abl|Gender=Fem|Number=Sing"),
     ("bona", "bonus", "ADJ", "Case=Abl|Gender=Fem|Number=Sing"),
     ("et", "et", "CCONJ", ""),
     ("cura", "cura", "NOUN", "Case=Abl|Gender=Fem|Number=Sing"),
     ("privata", "privatus", "ADJ", "Case=Abl|Gender=Fem|Number=Sing"),
     ("vivebat", "vivo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Imp|VerbForm=Fin"),
     (".", ".", "PUNCT", "")],
]


def machine(with_collocation: bool = True) -> dict:
    tokens, anns, n = [], [], 0
    for s, rows in enumerate(ROWS):
        for form, lemma, upos, feats in rows:
            tid = f"t{n:03d}"
            tokens.append({"id": tid, "form": form, "index": n, "sent_id": f"s{s}"})
            anns.append({"target": tid, "layer": "morph", "body": {"upos": upos, "feats": feats}})
            anns.append({"target": tid, "layer": "lemma", "body": f"https://w3id.org/latincy/lemma/{lemma}"})
            n += 1
    if with_collocation:
        anns.append({"target": "t002", "layer": "collocation", "body": "res publica", "kind": "mwe",
                     "span": ["t002", "t003"], "definition": "the state", "ppmi": 9.5})
    return {"meta": {}, "tokens": tokens, "annotations": anns}


def test_projection():
    nlp, sents, _, _ = read_machine(machine())
    assert nlp(sents[0]).collocations == [
        {"indices": [2, 3], "canonical": "res publica", "definition": "the state", "kind": "mwe", "ppmi": 9.5}]
    assert nlp(sents[1]).collocations == []
    assert "collocation" in nlp.layers


def test_bank_item():
    bank = bank_from_substrate(machine(), types=["collocation_pair"], count_per_type=3, seed=0)
    (ex,) = bank["exercises"]
    assert ex["type"] == "collocation_pair"
    assert ex["display"]["sentence"] == "Cato de ___A___ ___B___ dixit."
    assert ex["correct_answer"] == "re|publica"
    # same POS, case and number, another lemma: grammar can't decide
    assert set(ex["display"]["options_a"]) == {"re", "vita", "cura"}
    assert set(ex["display"]["options_b"]) == {"publica", "bona", "privata"}
    assert ex["metadata"] == {"canonical": "res publica", "definition": "the state", "kind": "mwe", "ppmi_score": 9.5}


def test_skipped_without_layer(capsys):
    bank = bank_from_substrate(machine(with_collocation=False), types=["collocation_pair"], seed=0)
    assert bank["exercises"] == []
    assert bank["skipped"]["collocation_pair"]["unlock"] == "collocation"
    assert "add 'collocation' to reader.toml" in capsys.readouterr().err
    ok, _ = available_types(["collocation_pair"], {"collocation"})
    assert ok == ["collocation_pair"]
