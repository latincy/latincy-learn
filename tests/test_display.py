"""The display pass: v spelling, the doc's spacing, enclitics, sentence-initial capitals.

Tokens here are spaCy look-alikes (``text``, ``whitespace_``, ``_.orig_text``,
``_.is_enclitic``, a doc with ``user_data``), shaped like what
la_core_web_lg gives: ``Token.text`` u-only, the passage's spelling in
``orig_text``, a split enclitic with no space after its host.
"""
from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from latincy_learn import display as dsp
from latincy_learn.data.lexicon import Orthography
from latincy_learn.data.substrate import SubstrateNLP
from latincy_learn.docs import doc_cache
from latincy_learn.dynamics.components import components

from tests.conftest import make_mock_doc, make_mock_token


class Tok:
    def __init__(self, doc, i, text, ws=" ", orig=None, enclitic=False, pos="NOUN", lemma=None, start=False):
        self.doc, self.i, self.text, self.whitespace_ = doc, i, text, ws
        self._ = SimpleNamespace(orig_text=orig, is_enclitic=enclitic)
        self.pos_, self.lemma_ = pos, lemma if lemma is not None else text.lower()
        self.is_sent_start = start or i == 0
        self.ent_iob_, self.ent_type_ = "O", ""
        self.morph = SimpleNamespace(to_dict=lambda: {})


class Doc:
    """``spec``: (text, whitespace, orig_text, is_enclitic[, pos[, lemma]])."""

    def __init__(self, spec):
        self.user_data: dict = {}
        self._toks = [Tok(self, i, *row) for i, row in enumerate(spec)]

    def __iter__(self):
        return iter(self._toks)

    def __getitem__(self, i):
        return self._toks[i]

    def __len__(self):
        return len(self._toks)


def vergil() -> Doc:
    # "Arma virumque cano, Troiae qui primus ab oris Italiam venit."
    return Doc([
        ("Arma", " ", "Arma", False), ("uirum", "", "uirumque", False), ("que", " ", None, True),
        ("cano", "", "cano", False, "VERB"), (",", " ", ",", False, "PUNCT"),
        ("Troiae", " ", "Troiae", False, "PROPN"), ("qui", " ", "qui", False, "PRON"),
        ("primus", " ", "primus", False, "ADJ"), ("ab", " ", "ab", False, "ADP"), ("oris", " ", "oris", False),
        ("Italiam", " ", "Italiam", False, "PROPN"), ("uenit", "", "venit", False, "VERB"),
        (".", "", ".", False, "PUNCT"),
    ])


class TestSurface:
    def test_original_spelling_is_shown(self):
        doc = vergil()
        assert dsp.surface(doc[11]) == "venit"
        assert dsp.surface(doc[0]) == "Arma"

    def test_split_host_written_back_u_only_is_respelled(self):
        # The enclitic splitter writes back the model's spelling (uirumque).
        pytest.importorskip("latincy_preprocess")
        doc = vergil()
        assert dsp.words(doc)[1:3] == ["virum", "que"]

    def test_host_with_v_original_gives_both_parts(self):
        doc = Doc([("uirum", "", "virumque", False), ("que", " ", None, True), ("cano", "", "cano", False)])
        assert dsp.words(doc) == ["virum", "que", "cano"]

    def test_misaligned_original_is_ignored(self):
        doc = Doc([("auus", " ", "Acrisius", False), ("erat", "", "erat", False)])
        assert dsp.surface(doc[0]) == "auus" or dsp.surface(doc[0]) == "avus"   # never "Acri"

    def test_lost_original_in_a_v_passage_is_restored(self):
        pytest.importorskip("latincy_preprocess")
        doc = Doc([("uehemens", " ", None, False), ("et", " ", "et", False), ("uolebat", "", "volebat", False)])
        assert dsp.words(doc) == ["vehemens", "et", "volebat"]

    def test_u_only_passage_gets_v_restored(self):
        pytest.importorskip("latincy_preprocess")
        doc = Doc([("Iouis", " ", "Iouis", False, "PROPN"), ("auus", "", "auus", False)])
        assert dsp.words(doc) == ["Iovis", "avus"]

    def test_passage_verdict_overrides_the_sentence(self):
        # A sentence with no v-word in a passage that prints v: not respelled.
        doc = Doc([("persuasit", " ", "persuasit", False, "VERB"), ("metuens", "", "metuens", False)])
        dsp.remember_surface(doc, passage_uses_v=True)
        assert dsp.words(doc) == ["persuasit", "metuens"]

    def test_tokens_without_orig_text_keep_their_text(self):
        token = make_mock_token("auus")                     # MagicMock: _.orig_text is no string
        assert dsp.surface(token) == "auus"
        substrate = SubstrateNLP()("auus uenit")
        assert dsp.words(substrate) == ["auus", "uenit"]

    def test_doc_cache_tells_each_sentence_the_passages_verdict(self):
        class Span:
            def __init__(self, doc):
                self._doc, self.text = doc, " ".join(t.text for t in doc)

            def as_doc(self, copy_user_data=False):
                return self._doc

        a = Doc([("Iouis", " ", "Iovis", False, "PROPN"), ("uenit", "", "venit", False, "VERB"), (".", " ", ".", False)])
        b = Doc([("persuasit", "", "persuasit", False, "VERB"), (".", "", ".", False)])

        class Whole:
            sents = [Span(a), Span(b)]

            def __iter__(self):
                return iter([*a, *b])

        cache, sentences = doc_cache(Whole())
        assert len(sentences) == 2
        assert b.user_data[dsp.USES_V_KEY] is True
        assert dsp.words(b) == ["persuasit", "."]


class TestSpacing:
    def test_sentence_text_uses_the_docs_whitespace(self):
        pytest.importorskip("latincy_preprocess")
        assert dsp.sentence_text(vergil()) == "Arma virumque cano, Troiae qui primus ab oris Italiam venit."

    def test_replace_puts_a_blank_in_a_tokens_place(self):
        doc = vergil()
        assert dsp.sentence_text(doc, {11: "______"}).endswith("Italiam ______.")

    def test_without_whitespace_no_space_before_punctuation(self):
        doc = SubstrateNLP()("Acrisius regem timebat .")
        assert dsp.sentence_text(doc) == "Acrisius regem timebat."
        assert dsp.sentence_text(doc, {0: "_____"}) == "_____ regem timebat."

    def test_removed_tokens_are_bridged_with_one_space(self):
        doc = vergil()
        kept = [t for t in doc if t.i not in (5, 6)]
        assert dsp.sentence_text(kept)[:20].startswith("Arma ")
        assert ", primus" in dsp.sentence_text(kept)

    def test_join_tokens(self):
        assert dsp.join_tokens(["Arma", "virum", "que", "cano", ",", "Troiae", "."], [2]) == "Arma virumque cano, Troiae."


class TestEnclitics:
    def test_glue_indices(self):
        assert dsp.glue_indices(vergil()) == [2]

    def test_glue_without_the_flag(self):
        doc = Doc([("uirum", "", None, None), ("que", " ", None, None), ("cano", "", None, None)])
        for t in doc:
            t._ = SimpleNamespace()                         # no is_enclitic at all
        assert dsp.glue_indices(doc) == [1]

    def test_mock_and_substrate_tokens_have_no_glue(self):
        assert dsp.glue_indices([make_mock_token("uirum"), make_mock_token("que", i=1)]) == []
        assert dsp.glue_indices(SubstrateNLP()("uirum que cano")) == []

    def test_compound_and_merged_words(self):
        pytest.importorskip("latincy_preprocess")
        doc = vergil()
        toks = list(doc)
        assert dsp.in_compound(toks, 1) and dsp.in_compound(toks, 2) and not dsp.in_compound(toks, 3)
        assert dsp.merged_words(doc)[:3] == ["Arma", "virumque", "cano"]


class TestLemmaSpelling:
    def test_orthography_show(self):
        pytest.importorskip("latincy_preprocess")
        assert Orthography("Iovis volebat").show("uolo") == "volo"
        assert Orthography("Iouis uolebat").show("uolo") == "uolo"
        assert Orthography("Iovis volebat").apply("ambulavit") == "ambulavit"   # Whitaker's v kept
        assert Orthography("Iouis uolebat").apply("ambulavit") == "ambulauit"

    def test_spell_like(self):
        pytest.importorskip("latincy_preprocess")
        assert dsp.spell_like(vergil(), "uenio") == "venio"
        assert dsp.spell_like(SubstrateNLP()("auus uenit"), "uenio") == "uenio"

    def test_component_keys_fold_u_and_v(self):
        assert components({"type": "t", "metadata": {"lemma": "Volo"}, "pairs": [{"form": "Iovis"}]})[:2] == \
            ("lemma:uolo", "form:iouis")


class TestCards:
    def test_list_form_lowers_a_sentence_initial_common_word(self):
        from latincy_learn.generation import _list_form

        doc = Doc([("Tum", " ", "Tum", False, "ADV"), ("Perseus", " ", "Perseus", False, "PROPN")])
        assert _list_form(list(doc), 0) == "tum"
        doc2 = Doc([("Perseus", " ", "Perseus", False, "PROPN"), ("uenit", "", "venit", False, "VERB")])
        assert _list_form(list(doc2), 0) == "Perseus"
        assert _list_form(list(doc2), 1) == "venit"

    def test_bank_writes_glue_only_when_there_is_some(self):
        from latincy_learn.bank import serialize_exercise
        from latincy_learn.exercises.case_function import CaseFunctionExercise

        ex = CaseFunctionExercise()
        ex.prepare(tokens=["Arma", "virum", "que", "cano"], target_idx=1, function="direct_object", case="Acc")
        assert "glue" not in serialize_exercise(ex, "x")["display"]
        ex.glue = (2,)
        assert serialize_exercise(ex, "x")["display"]["glue"] == [2]

    def test_free_response_cue_alternates_and_never_gives_the_answer(self):
        from latincy_learn.generation import CueTurns, make_free_response_exercise

        def nlp(text):
            return make_mock_doc([
                make_mock_token("Perseus", lemma="Perseus", pos="PROPN", i=0),
                make_mock_token("arcam", lemma="arca", pos="NOUN", i=1, morph_features={"Case": "Acc", "Number": "Sing"}),
                make_mock_token("uidit", lemma="uideo", pos="VERB", i=2),
            ])

        turns = CueTurns()
        kinds = []
        for seed in range(4):
            random.seed(seed)
            ex = make_free_response_exercise(nlp, "Perseus arcam uidit", None,
                                             passage_glosses={"arcam": "chest", "uidit": "see"}, cue_turns=turns)
            cue = ex.present()["cue"]
            assert cue["text"].lower() not in ("arcam", "uidit")
            kinds.append(cue["kind"])
        assert kinds == ["lemma", "gloss", "lemma", "gloss"]

    def test_free_response_lemma_cue_without_glosses(self):
        from latincy_learn.bank import serialize_exercise
        from latincy_learn.generation import make_free_response_exercise

        def nlp(text):
            return make_mock_doc([
                make_mock_token("arcam", lemma="arca", pos="NOUN", i=0, morph_features={"Case": "Acc", "Number": "Sing"}),
                make_mock_token("uidit", lemma="uideo", pos="VERB", i=1),
            ])

        ex = make_free_response_exercise(nlp, "arcam uidit")
        item = serialize_exercise(ex, "x")
        assert item["display"]["cue"]["kind"] == "lemma"
        assert item["display"]["cue"]["text"] in ("arca", "uideo")
        assert "accepted" not in item                     # one spelling: the card keeps its shape

    def test_free_response_accepts_other_spellings(self, monkeypatch):
        from latincy_learn.bank import serialize_exercise
        from latincy_learn.data import lexicon as lx
        from latincy_learn.generation import make_free_response_exercise

        def nlp(text):
            return make_mock_doc([
                make_mock_token("quid", lemma="quis", pos="PRON", i=0),
                make_mock_token("consili", lemma="consilium", pos="NOUN", i=1,
                                morph_features={"Case": "Gen", "Gender": "Neut", "Number": "Sing"}),
            ])

        monkeypatch.setattr(lx, "cell_spellings", lambda lemma, upos, target, attested=None:
                            ["consilii", "consili"] if lemma == "consilium" else [])
        ex = make_free_response_exercise(nlp, "quid consili")
        assert ex._target_idx == 1                        # a pronoun is never the blank
        assert ex.evaluate("consilii").correct and ex.evaluate("consili").correct
        assert not ex.evaluate("consilio").correct and not ex.evaluate("  ").correct
        assert serialize_exercise(ex, "x")["accepted"] == ["consili", "consilii"]


_V3 = "Mood=Ind|Number=Sing|Person=3|Tense=Imp|Voice=Act|VerbForm=Fin"


class TestLooseEnds:
    def test_dep_click_alternatives_keep_nominal_conjuncts_only(self):
        from latincy_learn.generation import dep_click_alternatives
        from tests.conftest import make_parsed

        # "Marcus et Iulia ambulabant et cantabant ." — cantabant is a verb hung on Iulia
        nlp, (s,) = make_parsed([[
            ("Marcus", "Marcus", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 3, ""),
            ("et", "et", "CCONJ", "", "cc", 2, ""),
            ("Iulia", "Iulia", "PROPN", "Case=Nom|Gender=Fem|Number=Sing", "conj", 0, ""),
            ("ambulabant", "ambulo", "VERB", _V3.replace("Sing", "Plur"), "root", None, ""),
            ("et", "et", "CCONJ", "", "cc", 5, ""),
            ("cantabant", "canto", "VERB", _V3.replace("Sing", "Plur"), "conj", 0, ""),
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ]])
        also, near = dep_click_alternatives(nlp(s), "nsubj", 3, 0)
        assert also == [2]

    def test_dep_click_alternatives_check_a_second_object(self):
        from latincy_learn.generation import dep_click_alternatives
        from tests.conftest import make_parsed

        # "puerum in arcam misit ." with arcam (in a prepositional phrase) also filed obj
        nlp, (s,) = make_parsed([[
            ("puerum", "puer", "NOUN", "Case=Acc|Gender=Masc|Number=Sing", "obj", 3, ""),
            ("in", "in", "ADP", "", "case", 2, ""),
            ("arcam", "arca", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 3, ""),
            ("misit", "mitto", "VERB", _V3.replace("Imp", "Past"), "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ]])
        also, _ = dep_click_alternatives(nlp(s), "obj", 3, 0)
        assert 2 not in also

    def test_recall_and_tiles_need_a_finite_main_verb(self):
        from latincy_learn.textbook import make_recall_exercise, make_sentence_tiles_exercise
        from tests.conftest import make_parsed

        heading = [
            ("Hannibal", "Hannibal", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "root", None, ""),
            (",", ",", "PUNCT", "", "punct", 2, ""),
            ("Hamilcaris", "Hamilcar", "PROPN", "Case=Gen|Gender=Masc|Number=Sing", "nmod", 3, ""),
            ("filius", "filius", "NOUN", "Case=Nom|Gender=Masc|Number=Sing", "appos", 0, ""),
            (",", ",", "PUNCT", "", "punct", 5, ""),
            ("Karthaginiensis", "Karthaginiensis", "ADJ", "Case=Nom|Gender=Masc|Number=Sing", "amod", 0, ""),
            (".", ".", "PUNCT", "", "punct", 0, ""),
        ]
        clause = [
            ("Acrisius", "Acrisius", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 3, ""),
            ("filiam", "filia", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 3, ""),
            ("suam", "suus", "DET", "Case=Acc|Gender=Fem|Number=Sing", "det", 1, ""),
            ("timebat", "timeo", "VERB", _V3, "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ]
        nlp, (h, c) = make_parsed([heading, clause])
        assert make_recall_exercise(nlp, h) is None and make_sentence_tiles_exercise(nlp, h) is None
        assert make_recall_exercise(nlp, c) is not None
        tiles = make_sentence_tiles_exercise(nlp, c).present()["tiles"]
        assert "Acrisius" in tiles                       # a name keeps its capital

    def test_tiles_lower_a_sentence_initial_common_word(self):
        from latincy_learn.textbook import make_sentence_tiles_exercise
        from tests.conftest import make_parsed

        nlp, (s,) = make_parsed([[
            ("Tum", "tum", "ADV", "", "advmod", 3, ""),
            ("arcam", "arca", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 3, ""),
            ("magnam", "magnus", "ADJ", "Case=Acc|Gender=Fem|Number=Sing", "amod", 1, ""),
            ("fecit", "facio", "VERB", _V3.replace("Imp", "Past"), "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 3, ""),
        ]])
        ex = make_sentence_tiles_exercise(nlp, s)
        assert "tum" in ex.present()["tiles"] and ex.answer.startswith("Tum")

    def test_deponent_is_read_off_the_attested_entry(self, monkeypatch):
        from latincy_learn import textbook_rewrite as rw

        monkeypatch.setattr(rw.lx, "entry_info", lambda lemma, upos="", attested=None: {"verb_kind": "DEP"})
        assert rw._deponent("loquor", "loquitur") is True
        monkeypatch.setattr(rw.lx, "entry_info", lambda lemma, upos="", attested=None: {"verb_kind": "TRANS"})
        assert rw._deponent("amo", "amatur") is False

    def test_passage_pools_read_only_usable_sentences(self):
        from latincy_learn.generation import passage_lexicon, usable_sentences
        from tests.conftest import make_parsed

        good = [
            ("Acrisius", "Acrisius", "PROPN", "Case=Nom|Gender=Masc|Number=Sing", "nsubj", 2, ""),
            ("filiam", "filia", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 2, ""),
            ("timebat", "timeo", "VERB", _V3, "root", None, ""),
            (".", ".", "PUNCT", "", "punct", 2, ""),
        ]
        bracketed = [
            ("[", "[", "PUNCT", "", "punct", 2, ""),
            ("pueros", "puer", "NOUN", "Case=Acc|Gender=Masc|Number=Plur", "obj", 2, ""),
            ("necabat", "neco", "VERB", _V3, "root", None, ""),
            ("]", "]", "PUNCT", "", "punct", 2, ""),
        ]
        nlp, sents = make_parsed([good, bracketed])
        usable = usable_sentences(nlp, sents)
        assert usable == sents[:1]
        assert "pueros" not in passage_lexicon(nlp, usable)
        assert "timebat" in passage_lexicon(nlp, usable)

    def test_a_bracket_spanning_sentences_leaves_them_out(self):
        from latincy_learn.generation import usable_sentences
        from tests.conftest import make_parsed

        def clause(subj, verb, end="."):
            return [(subj, subj, "PROPN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 1, ""),
                    (verb, verb, "VERB", _V3, "root", None, ""),
                    (end, end, "PUNCT", "", "punct", 1, "")]

        opens = [("[", "[", "PUNCT", "", "punct", 1, "")] + clause("Belgae", "spectant")
        inside = clause("Aquitania", "pertinet")
        closes = [("]", "]", "PUNCT", "", "punct", 2, "")] + clause("Orgetorix", "fuit")
        after = clause("Danae", "timebat")
        nlp, sents = make_parsed([opens, inside, closes, after])
        assert usable_sentences(nlp, sents) == sents[3:]

    def test_whole_sentence_types_skip_clauses_cut_at_a_colon_or_semicolon(self):
        from latincy_learn.generation import usable_sentences, whole_sentences
        from tests.conftest import make_parsed

        colon = [("Helvetii", "Helvetii", "PROPN", "Case=Nom|Gender=Masc|Number=Plur", "nsubj", 1, ""),
                 ("continentur", "contineo", "VERB", _V3, "root", None, ""),
                 (":", ":", "PUNCT", "", "punct", 1, "")]
        semi = [("Urbs", "urbs", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 1, ""),
                ("fuit", "sum", "AUX", _V3, "root", None, ""),
                (";", ";", "PUNCT", "", "punct", 1, "")]
        relative = [("quam", "qui", "PRON", "Case=Acc|Gender=Fem|Number=Sing", "obj", 2, ""),
                    ("Iuno", "Iuno", "PROPN", "Case=Nom|Gender=Fem|Number=Sing", "nsubj", 2, ""),
                    ("coluit", "colo", "VERB", _V3, "root", None, ""),
                    (".", ".", "PUNCT", "", "punct", 2, "")]
        nlp, sents = make_parsed([colon, semi, relative, semi])
        usable = usable_sentences(nlp, sents)
        assert usable == sents                          # other types keep all four
        # cut at the colon; the relative whose antecedent is before the semicolon
        assert whole_sentences(nlp, sents) == [sents[1], sents[3]]

    def test_bracket_gate_edge_cases(self, monkeypatch):
        """Code review of f1279ca: a stray "]", a "[" never closed nearby, and
        a closing quote after the colon."""
        from latincy_learn import generation as g

        monkeypatch.setattr(g, "_passes_gate", lambda nlp, s: True)
        # a stray "]" first must not disarm the next real bracket
        assert g.usable_sentences(None, ["a].", "b [x.", "c.", "d].", "e."]) == ["a].", "b [x.", "d].", "e."]
        # a "[" with no "]" within reach is stray: the passage after it is kept
        far = ["a [1."] + [f"s{i}." for i in range(20)] + ["z 2]."]
        assert g.usable_sentences(None, far) == far
        # the same text inside and outside a bracket: only the outside copy is whole
        sents = ["a [x.", "Haec ita sunt.", "b].", "Haec ita sunt."]
        assert g.usable_sentences(None, sents) == ["a [x.", "b].", "Haec ita sunt."]
        assert g._whole_indices(None, sents, g._usable_indices(None, sents)) == [0, 2, 3]
        assert g._last_mark('haec verba continentur:\u201d') == ":"


class TestQuizRender:
    def test_cue_and_glue(self):
        from latincy_learn.quiz import render

        q, a = render({"type": "free_response_cloze", "correct_answer": "divisa",
                       "display": {"sentence": "Gallia est omnis ______ in partes tres.",
                                   "cue": {"kind": "lemma", "text": "divido"}}})
        assert q == ["Gallia est omnis ______ (divido) in partes tres."] and a == ["divisa"]
        q, _ = render({"type": "case_function", "correct_answer": "direct object",
                       "display": {"tokens": ["Arma", "virum", "que", "cano", "."], "target_index": 1, "glue": [2],
                                   "options": ["subject", "direct object"]}})
        assert q[0] == "Arma [virum]que cano."

    def test_grid_key_lists_accepted_spellings(self):
        from latincy_learn.quiz import render

        _, key = render({"type": "decline_typed", "answer_cells": {"Gen|Sing": "consilii", "Nom|Sing": "consilium"},
                         "accepted_cells": {"Gen|Sing": ["consili"]},
                         "display": {"mode": "type", "lemma": "consilium", "row_feature": "Case",
                                     "rows": ["Nom", "Gen"], "col_feature": "Number", "cols": ["Sing"],
                                     "attested": []}})
        assert "| Gen | consilii / consili |" in key


class TestFindings:
    def test_nothing_is_recorded_without_a_sink(self):
        from latincy_learn import findings

        assert not findings.active()
        findings.record(make_mock_token("arcam"), "feats", "x")      # a no-op

    def test_a_skip_is_recorded_once(self, tmp_path):
        from latincy_learn import findings
        from latincy_learn.generation import _parse_is_sound
        from tests.conftest import make_parsed

        # "magnus arcam fecit": the adjective disagrees with its noun
        nlp, (s,) = make_parsed([[
            ("magnus", "magnus", "ADJ", "Case=Nom|Gender=Masc|Number=Sing", "amod", 1, ""),
            ("arcam", "arca", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", "obj", 2, ""),
            ("fecit", "facio", "VERB", _V3.replace("Imp", "Past"), "root", None, ""),
        ]])
        token = nlp(s)[0]
        path = tmp_path / "f.jsonl"
        with findings.to_jsonl(path) as got:
            assert _parse_is_sound(token) is False
            assert _parse_is_sound(token) is False
        assert not findings.active()
        assert [(r["check"], r["token"], r["observed"]["head"]) for r in got] == \
            [("adjective_disagrees_with_head", "magnus", "arcam")]
        assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_gloss_cue_is_trimmed_to_whole_senses():
    """A cue sits inside the sentence: at most two senses, about 32 characters."""
    from types import SimpleNamespace

    from latincy_learn.generation import _cue_gloss

    tok = SimpleNamespace(text="legibus", pos_="NOUN", lemma_="lex")
    cue = _cue_gloss(tok, None, {"legibus": "a bill which has become a law, a law, a statute"})
    assert cue == "a bill which has become a law"
    assert _cue_gloss(tok, None, {"legibus": "law"}) == "law"
    # A first sense too long to show whole gives no gloss (the card falls back to the lemma).
    assert _cue_gloss(tok, None, {"legibus": "The state or quality of being daring, boldness"}) == ""
