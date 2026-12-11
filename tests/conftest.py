"""Shared mock infrastructure — no LatinCy install needed for tests."""
from __future__ import annotations

from unittest.mock import MagicMock


def make_mock_morph(features: dict[str, str] | None = None) -> MagicMock:
    """Create a mock spaCy MorphAnalysis."""
    morph = MagicMock()
    morph.to_dict.return_value = features or {}
    return morph


def make_mock_token(
    text: str,
    lemma: str = "",
    pos: str = "NOUN",
    morph_features: dict[str, str] | None = None,
    has_vector: bool = True,
    vector: list[float] | None = None,
    i: int = 0,
) -> MagicMock:
    """Create a mock spaCy Token."""
    token = MagicMock()
    token.text = text
    token.lemma_ = lemma or text.lower()
    token.pos_ = pos
    token.morph = make_mock_morph(morph_features)
    token.has_vector = has_vector
    token.vector = vector or [0.1] * 10
    token.i = i
    token.dep_ = "nsubj"
    token.similarity = lambda other: 0.5
    return token


def make_mock_doc(tokens: list[MagicMock]) -> MagicMock:
    """Create a mock spaCy Doc."""
    doc = MagicMock()
    doc.__iter__ = lambda self: iter(tokens)
    doc.__getitem__ = lambda self, idx: tokens[idx]
    doc.__len__ = lambda self: len(tokens)
    doc.__bool__ = lambda self: True
    return doc


# Default sentence: "Gallia est omnis divisa"
DEFAULT_TOKENS = [
    make_mock_token(
        "Gallia", lemma="gallia", pos="PROPN", i=0,
        morph_features={"Case": "Nom", "Number": "Sing"},
    ),
    make_mock_token(
        "est", lemma="sum", pos="AUX", i=1,
        morph_features={"Tense": "Pres", "Person": "3", "Number": "Sing"},
    ),
    make_mock_token(
        "omnis", lemma="omnis", pos="ADJ", i=2,
        morph_features={"Case": "Nom", "Number": "Sing", "Gender": "Fem"},
    ),
    make_mock_token(
        "divisa", lemma="divido", pos="VERB", i=3,
        morph_features={"Tense": "Past", "Voice": "Pass", "Gender": "Fem"},
    ),
]


def make_mock_nlp(
    tokens_by_text: dict[str, list[MagicMock]] | None = None,
) -> MagicMock:
    """Create a mock spaCy nlp pipeline.

    For any sentence not in *tokens_by_text*, returns DEFAULT_TOKENS.
    For single-word inputs, returns a one-token doc.
    """
    tokens_by_text = tokens_by_text or {}

    def _nlp(text: str) -> MagicMock:
        if text in tokens_by_text:
            return make_mock_doc(tokens_by_text[text])
        if " " not in text.strip():
            token = make_mock_token(text, lemma=text.lower(), i=0)
            return make_mock_doc([token])
        return make_mock_doc(DEFAULT_TOKENS)

    nlp = MagicMock(side_effect=_nlp)
    return nlp


# -- Parsed passages (syntax + morph + entities), via the real substrate path --


def make_parsed(sentences: list[list[tuple]]) -> tuple:
    """Build ``(nlp, sentence_strings)`` from hand-annotated sentences.

    Each row is ``(form, lemma, upos, feats, deprel, head, ent)`` with ``head``
    a sentence-local index (``None`` for the root) and ``ent`` an entity label
    or ``""``. The rows go through a viewer-shaped substrate and
    ``read_machine``, so tests exercise the same projection the viewer uses.
    """
    from latincy_learn.data.substrate import read_machine

    tokens: list[dict] = []
    annotations: list[dict] = []
    n = 0
    for s, rows in enumerate(sentences):
        base = n
        for j, (form, lemma, upos, feats, deprel, head, ent) in enumerate(rows):
            tid = f"t{base + j:04d}"
            tokens.append({"id": tid, "form": form, "index": base + j, "sent_id": f"s{s}"})
            annotations.append({"target": tid, "layer": "morph", "body": {"upos": upos, "feats": feats}})
            annotations.append({"target": tid, "layer": "lemma", "body": f"https://w3id.org/latincy/lemma/{lemma}"})
            annotations.append({"target": tid, "layer": "syntax", "body": {
                "deprel": deprel, "head_id": f"t{base + head:04d}" if head is not None else None}})
            if ent:
                annotations.append({"target": tid, "layer": "entity", "body": ent, "span": [tid]})
        n += len(rows)
    nlp, strings, _, _ = read_machine({"meta": {}, "tokens": tokens, "annotations": annotations})
    return nlp, strings


# A small Perseus passage with the relations the textbook drills ask about.
PERSEUS = [
    # 0 "Danae filium Perseum peperit ."
    [("Danae", "Danae", "PROPN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 3, "PERSON"),
     ("filium", "filius", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 3, ""),
     ("Perseum", "Perseus", "PROPN", "Case=Acc|Gender=Masc|Number=Sing", "appos", 1, "PERSON"),
     ("peperit", "pario", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Past|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 3, "")],
    # 1 "Acrisius filiae magnam arcam dedit ."
    [("Acrisius", "Acrisius", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 4, "PERSON"),
     ("filiae", "filia", "NOUN", "Case=Dat|Gender=Fem|Number=Sing", "iobj", 4, ""),
     ("magnam", "magnus", "ADJ", "Case=Acc|Gender=Fem|Number=Sing|Degree=Pos", "amod", 3, ""),
     ("arcam", "arca", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 4, ""),
     ("dedit", "do", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Past|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 4, "")],
    # 2 "Iuppiter puerum regis servabat ."
    [("Iuppiter", "Iuppiter", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 3, "PERSON"),
     ("puerum", "puer", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 3, ""),
     ("regis", "rex", "NOUN", "Case=Gen|Gender=Masc|Number=Sing", "nmod", 1, ""),
     ("servabat", "servo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 3, "")],
    # 3 "Perseus , quem rex timebat , in insula vivebat ."
    [("Perseus", "Perseus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 8, "PERSON"),
     (",", ",", "PUNCT", "", "punct", 4, ""),
     ("quem", "qui", "PRON", "Case=Acc|Gender=Masc|Number=Sing|PronType=Rel", "obj", 4, ""),
     ("rex", "rex", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 4, ""),
     ("timebat", "timeo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin", "acl:relcl", 0, ""),
     (",", ",", "PUNCT", "", "punct", 4, ""),
     ("in", "in", "ADP", "", "case", 7, ""),
     ("insula", "insula", "NOUN", "Case=Abl|Gender=Fem|Number=Sing", "obl", 8, ""),
     ("vivebat", "vivo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 8, "")],
    # 4 "Arcam Danae timebat ." (object fronted)
    [("Arcam", "arca", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 2, ""),
     ("Danae", "Danae", "PROPN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 2, "PERSON"),
     ("timebat", "timeo", "VERB", "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin", "root", None, ""),
     (".", ".", "PUNCT", "", "punct", 2, "")],
]


def parsed_machine(sentences: list[list[tuple]]) -> dict:
    """A viewer-shaped substrate dict from hand-annotated sentences.

    Rows as in :func:`make_parsed`; an optional eighth field is the token's
    English gloss. For tests that need the machine itself
    (``bank_from_substrate``) rather than its projection.
    """
    tokens: list[dict] = []
    annotations: list[dict] = []
    n = 0
    for s, rows in enumerate(sentences):
        base = n
        for j, row in enumerate(rows):
            form, lemma, upos, feats, deprel, head, ent = row[:7]
            tid = f"t{base + j:04d}"
            tokens.append({"id": tid, "form": form, "index": base + j, "sent_id": f"s{s}"})
            annotations.append({"target": tid, "layer": "morph", "body": {"upos": upos, "feats": feats}})
            annotations.append({"target": tid, "layer": "lemma", "body": f"https://w3id.org/latincy/lemma/{lemma}"})
            annotations.append({"target": tid, "layer": "syntax", "body": {
                "deprel": deprel, "head_id": f"t{base + head:04d}" if head is not None else None}})
            if ent:
                annotations.append({"target": tid, "layer": "entity", "body": ent, "span": [tid]})
            if len(row) > 7 and row[7]:
                annotations.append({"target": tid, "layer": "gloss", "body": row[7]})
        n += len(rows)
    return {"meta": {}, "tokens": tokens, "annotations": annotations}


# A passage that carries every blank type with no lexicon and no model: each
# blank has three other passage words in its own paradigm cell (cloze), two
# sentences hold a non-adjacent pair of nouns whose lemmas the passage has in
# three cases (double cloze), and four people are named (who is who).
_V3 = "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin"


def _n(case: str, gender: str = "Masc") -> str:
    return f"Case={case}|Gender={gender}|Number=Sing"


REGIA = [
    # 0 "Acrisius regem timebat ."
    [("Acrisius", "Acrisius", "PROPN", _n("Nom"), "nsubj", 2, "PERSON"),
     ("regem", "rex", "NOUN", _n("Acc"), "obj", 2, "", "king"),
     ("timebat", "timeo", "VERB", _V3, "root", None, "", "fear"),
     (".", ".", "PUNCT", "", "punct", 2, "")],
    # 1 "Danae puerum in arca servabat ."
    [("Danae", "Danae", "PROPN", _n("Nom", "Fem"), "nsubj", 4, "PERSON"),
     ("puerum", "puer", "NOUN", _n("Acc"), "obj", 4, "", "boy"),
     ("in", "in", "ADP", "", "case", 3, ""),
     ("arca", "arca", "NOUN", _n("Abl", "Fem"), "obl", 4, "", "chest"),
     ("servabat", "servo", "VERB", _V3, "root", None, "", "save, guard"),
     (".", ".", "PUNCT", "", "punct", 4, "")],
    # 2 "Iuppiter matrem regis amabat ."
    [("Iuppiter", "Iuppiter", "PROPN", _n("Nom"), "nsubj", 3, "PERSON"),
     ("matrem", "mater", "NOUN", _n("Acc", "Fem"), "obj", 3, "", "mother"),
     ("regis", "rex", "NOUN", _n("Gen"), "nmod", 1, "", "king"),
     ("amabat", "amo", "VERB", _V3, "root", None, "", "love"),
     (".", ".", "PUNCT", "", "punct", 3, "")],
    # 3 "Rex in insula puerum timebat ."
    [("Rex", "rex", "NOUN", _n("Nom"), "nsubj", 4, "", "king"),
     ("in", "in", "ADP", "", "case", 2, ""),
     ("insula", "insula", "NOUN", _n("Abl", "Fem"), "obl", 4, "", "island"),
     ("puerum", "puer", "NOUN", _n("Acc"), "obj", 4, "", "boy"),
     ("timebat", "timeo", "VERB", _V3, "root", None, "", "fear"),
     (".", ".", "PUNCT", "", "punct", 4, "")],
    # 4 "Puer regi arcam dabat ."
    [("Puer", "puer", "NOUN", _n("Nom"), "nsubj", 3, "", "boy"),
     ("regi", "rex", "NOUN", _n("Dat"), "iobj", 3, "", "king"),
     ("arcam", "arca", "NOUN", _n("Acc", "Fem"), "obj", 3, "", "chest"),
     ("dabat", "do", "VERB", _V3, "root", None, "", "give"),
     (".", ".", "PUNCT", "", "punct", 3, "")],
    # 5 "Perseus cum matre pueri vivebat ."
    [("Perseus", "Perseus", "PROPN", _n("Nom"), "nsubj", 4, "PERSON"),
     ("cum", "cum", "ADP", "", "case", 2, ""),
     ("matre", "mater", "NOUN", _n("Abl", "Fem"), "obl", 4, "", "mother"),
     ("pueri", "puer", "NOUN", _n("Gen"), "nmod", 2, "", "boy"),
     ("vivebat", "vivo", "VERB", _V3, "root", None, "", "live"),
     (".", ".", "PUNCT", "", "punct", 4, "")],
    # 6 "Mater in insula puerum servabat ."
    [("Mater", "mater", "NOUN", _n("Nom", "Fem"), "nsubj", 4, "", "mother"),
     ("in", "in", "ADP", "", "case", 2, ""),
     ("insula", "insula", "NOUN", _n("Abl", "Fem"), "obl", 4, "", "island"),
     ("puerum", "puer", "NOUN", _n("Acc"), "obj", 4, "", "boy"),
     ("servabat", "servo", "VERB", _V3, "root", None, "", "save, guard"),
     (".", ".", "PUNCT", "", "punct", 4, "")],
]
