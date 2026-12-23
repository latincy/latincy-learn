"""Doc-pure core: exercises_from_doc / ExerciseSet over a duck-typed doc (no spaCy)."""
from __future__ import annotations
import re

import json

from latincy_learn.data.substrate import SubstrateDoc, SubstrateToken, read_machine
from latincy_learn.docs import ExerciseSet, doc_cache, doc_layers, exercises_from_doc
from latincy_learn.exercises.dep_click import DependencyClickExercise
from latincy_learn.exercises.double_cloze import DoubleClozeExercise
from latincy_learn.pipeline import ExerciseConfig, ExercisePipeline
from tests.conftest import REGIA, parsed_machine
from tests.test_substrate import S1, S2, make_machine

_ATTR = {"MORPH": "morph", "POS": "morph", "LEMMA": "lemma", "DEP": "syntax", "ENT_IOB": "entity"}


class FakeSpan:
    """A sentence span: ``.text`` and ``.as_doc()`` like spaCy's."""

    def __init__(self, tokens: list[SubstrateToken]) -> None:
        self._tokens = tokens

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self._tokens)

    def as_doc(self, copy_user_data: bool = False) -> SubstrateDoc:
        return SubstrateDoc(self._tokens)


class FakeVectors:
    shape = (10, 3)


class FakeVocab:
    vectors = FakeVectors()

    @staticmethod
    def get_vector(word: str) -> list[float]:
        return [0.0, 0.0, 0.0]


class FakeDoc(SubstrateDoc):
    """A whole-passage doc: ``.sents``, ``.has_annotation``, ``.vocab``."""

    def __init__(self, sentence_docs: list[SubstrateDoc], layers: set[str], vocab=None) -> None:
        self._sents = sentence_docs
        self._layers = layers
        self.vocab = vocab
        all_tokens: list[SubstrateToken] = []
        for sd in sentence_docs:
            for t in sd:
                all_tokens.append(SubstrateToken(text=t.text, i=len(all_tokens), lemma=t.lemma_,
                                                 pos=t.pos_, feats=t.morph.to_dict(),
                                                 ent_type=t.ent_type_, ent_iob=t.ent_iob_, dep=t.dep_))
        super().__init__(all_tokens)

    @property
    def sents(self):
        return [FakeSpan(list(sd)) for sd in self._sents]

    def has_annotation(self, attr: str) -> bool:
        return _ATTR[attr] in self._layers


def fake_doc(*, with_syntax: bool = False, vocab=None, rich: bool = False) -> FakeDoc:
    """``rich``: the seven-sentence REGIA passage, which holds what the blank
    and name types draw their options from (three sentences do not)."""
    if rich:
        machine = parsed_machine(REGIA)
        if not with_syntax:
            machine["annotations"] = [a for a in machine["annotations"] if a["layer"] != "syntax"]
    else:
        machine = make_machine(with_syntax=with_syntax, extra_sentence=True)
    nlp, sentences, _, _ = read_machine(machine)
    layers = {"morph", "lemma", "entity"} | ({"syntax"} if with_syntax else set())
    return FakeDoc([nlp(s) for s in sentences], layers, vocab=vocab)


class TestDocLayers:
    def test_from_has_annotation(self):
        assert doc_layers(fake_doc()) == {"morph", "lemma", "entity"}
        assert doc_layers(fake_doc(with_syntax=True)) == {"morph", "lemma", "entity", "syntax"}

    def test_vectors_from_vocab(self):
        assert "vectors" in doc_layers(fake_doc(vocab=FakeVocab()))

    def test_bare_object_reports_nothing(self):
        assert doc_layers(object()) == frozenset()


class TestDocCache:
    def test_sentences_registered_without_model_calls(self):
        doc = fake_doc()
        cache, sentences = doc_cache(doc)
        assert sentences[:2] == [S1, S2]
        assert cache(S1)[0].text == "Amicitia" and cache(S1)[0].i == 0
        assert cache(" ".join(sentences)) is doc
        assert cache.misses == 0
        assert cache.layers == {"morph", "lemma", "entity"}

    def test_doc_without_sents_is_one_sentence(self):
        nlp, _, _, _ = read_machine(make_machine())
        doc = nlp(S1)                                   # a plain SubstrateDoc: no .sents
        cache, sentences = doc_cache(doc)
        assert sentences == [S1] and cache(S1) is doc


class TestExercisesFromDoc:
    def test_projects_and_filters_by_layers(self):
        drills = exercises_from_doc(
            fake_doc(rich=True), types=["mc_cloze", "double_cloze", "dep_click", "odd_one_out"],
            count_per_type=2, seed="d-1",
        )
        assert isinstance(drills, ExerciseSet)
        assert set(drills.types()) == {"mc_cloze", "double_cloze"}
        assert any(isinstance(e, DoubleClozeExercise) for e in drills)
        assert drills.skipped == {
            "dep_click": {"missing": ["syntax"], "unlock": "parser"},
            "odd_one_out": {"missing": ["vectors"], "unlock": None},
        }
        assert drills.layers - {"lexicon"} == {"morph", "lemma", "entity"}

    def test_syntax_unlocks_dep_click(self):
        drills = exercises_from_doc(fake_doc(with_syntax=True), types=["dep_click"], seed="d-2")
        assert len(drills) == 1 and isinstance(drills[0], DependencyClickExercise)
        assert not drills.skipped

    def test_default_types_are_everything_available(self):
        drills = exercises_from_doc(fake_doc(with_syntax=True, rich=True), count_per_type=1, seed="d-3")
        assert {"mc_cloze", "morph_parse", "double_cloze", "dep_click", "who_is_who"} <= set(drills.types())
        # Every registered type is attempted; the ones this doc can't answer are reported.
        # Types that need latincy-lexicon are skipped too when the [lexicon] extra is absent.
        needs_lexicon = {t for t, why in drills.skipped.items() if "lexicon" in why["missing"]}
        lexicon_types = {"transform", "principal_parts", "principal_parts_extended", "decline_typed", "synopsis", "participle_rewrite"}
        assert needs_lexicon == (set() if "lexicon" in drills.layers else lexicon_types)
        assert set(drills.skipped) - needs_lexicon == {
            "odd_one_out", "free_translation", "semantic_pair", "collocation_pair"}

    def test_seed_reproducible(self):
        a = exercises_from_doc(fake_doc(), count_per_type=2, seed="same").to_dicts()
        b = exercises_from_doc(fake_doc(), count_per_type=2, seed="same").to_dicts()
        assert a == b


class TestExerciseSet:
    def _set(self):
        return exercises_from_doc(fake_doc(with_syntax=True), count_per_type=2, seed="s-1")

    def test_grouping_and_export(self):
        drills = self._set()
        by = drills.by_type()
        assert sum(len(v) for v in by.values()) == len(drills)
        assert list(by) == drills.types()
        bank = drills.to_bank()
        assert bank["exercise_count"] == len(drills) == len(bank["exercises"])
        assert [l for l in bank["layers"] if l != "lexicon"] == ["entity", "lemma", "morph", "syntax"]
        assert re.search(r"_[0-9a-f]{8}$", bank["exercises"][0]["id"])
        assert json.loads(drills.to_json()) == bank

    def test_empty_set(self):
        empty = ExerciseSet()
        assert len(empty) == 0 and empty.types() == [] and empty.to_bank()["exercise_count"] == 0


class TestPipelineWithoutModel:
    def test_process_uses_injected_nlp(self):
        pipe = ExercisePipeline(ExerciseConfig(types=("double_cloze", "dep_click"), count_per_type=1, seed="p-1"))
        pipe._nlp = lambda text: fake_doc(with_syntax=True)   # stand in for spacy.load(...)
        drills = pipe.process("ignored by the fake")
        # Without latincy-lexicon a double_cloze blank has only the passage's
        # forms of its lemma, too few in the fake doc for three options.
        from latincy_learn.data import lexicon as lx
        assert set(drills.types()) == ({"double_cloze", "dep_click"} if lx.available() else {"dep_click"})

    def test_config_defaults(self):
        cfg = ExerciseConfig()
        assert cfg.spacy_model == "la_core_web_lg" and cfg.types is None and cfg.use_glosses
        assert ExercisePipeline().config == cfg
