"""latincy-lexicon adapter: generation, matching, orthography, principal parts."""
from __future__ import annotations

import pytest

from latincy_learn.data import lexicon as L
from latincy_learn.generation import LAYER_INSTALL, available_types, resource_layers


class TestPureHelpers:
    """No latincy-lexicon needed."""

    def test_matches_requires_core_features(self):
        assert L.matches({"Case": "Abl", "Number": "Plur"}, {"Case": "Abl", "Number": "Plur", "Gender": "Fem"})
        assert not L.matches({"Case": "Abl"}, {"Case": "Abl", "Number": "Plur"})          # Number required
        assert not L.matches({"Case": "Dat", "Number": "Plur"}, {"Case": "Abl", "Number": "Plur"})
        assert L.matches({"Gender": "Com", "Case": "Nom", "Number": "Sing"},
                         {"Gender": "Fem", "Case": "Nom", "Number": "Sing"})

    def test_orthography(self):
        iu = L.Orthography("Acrisius rex Argiuorum Iuppiter")
        assert iu.apply("ambulavit") == "ambulauit" and iu.apply("majoribus") == "maioribus"
        jv = L.Orthography("Juppiter vidit")
        assert jv.apply("ambulavit") == "ambulavit" and jv.apply("majoribus") == "majoribus"

    def test_match_case(self):
        assert L.match_case("Iuppiter", "iovem") == "Iovem"
        assert L.match_case("puella", "puellam") == "puellam"

    def test_install_hint_in_skip_report(self, monkeypatch):
        from latincy_learn import generation

        class NeedsLexicon:
            REQUIRED_LAYERS = frozenset({"lemma", "lexicon"})

        monkeypatch.setitem(generation._TYPE_CLASS, "needs_lexicon", NeedsLexicon)
        _, skipped = available_types(["needs_lexicon"], {"lemma"})
        assert skipped["needs_lexicon"] == {
            "missing": ["lexicon"], "unlock": None, "install": LAYER_INSTALL["lexicon"],
        }


needs_lexicon = pytest.mark.skipif(not L.available(), reason="latincy-lexicon not installed")


@needs_lexicon
class TestWithLexicon:
    def test_resource_layer(self):
        assert "lexicon" in resource_layers()

    def test_reinflect(self):
        pres = {"Tense": "Pres", "Person": "3", "Number": "Sing", "Mood": "Ind", "Voice": "Act", "VerbForm": "Fin"}
        assert L.reinflect("ambulo", "VERB", pres, Tense="Past") == "ambulavit"
        assert L.reinflect("ambulo", "VERB", pres, Voice="Pass") == "ambulatur"
        imp = {"Tense": "Imp", "Person": "3", "Number": "Plur", "Mood": "Ind", "Voice": "Act"}
        assert L.reinflect("timeo", "VERB", imp, Tense="Fut") == "timebunt"      # not the future perfect
        assert L.reinflect("magnus", "ADJ", {"Case": "Abl", "Number": "Plur", "Gender": "Fem"}) == "magnis"
        assert L.reinflect("bellum", "NOUN", {"Case": "Acc", "Number": "Plur"}, Number="Sing") == "bellum"
        iu = L.Orthography("Argiuorum")
        assert L.reinflect("ambulo", "VERB", pres, orthography=iu, Tense="Past") == "ambulauit"

    def test_unknown_cell_is_none(self):
        # A noun has no tense; (a participle's Gen.Sg., "ambulantis", *is* a cell of ambulo)
        assert L.reinflect("puella", "NOUN", {"Tense": "Past", "Person": "3", "Number": "Sing"}) is None

    def test_principal_parts(self):
        assert L.principal_parts("ambulo", "VERB") == "ambulo, ambulare, ambulavi, ambulatum"
        assert L.principal_parts("rex", "NOUN") == "rex, regis, m."
        assert L.principal_parts("nusquamverbum") is None

    def test_paradigm(self):
        forms = [f for f, _ in L.paradigm("puella", "NOUN")]
        assert {"puella", "puellae", "puellam", "puellarum", "puellis", "puellas"} <= set(forms)


@needs_lexicon
class TestAlternateFiltering:
    """latincy-lexicon over-flags `alternate` on standard irregular-verb forms
    and on both -ium genitives; drop an alternate only when its cell has a
    clean form (regression: it / fert / esse / consilii went missing)."""

    PRES3S = {"Tense": "Pres", "Person": "3", "Number": "Sing", "Mood": "Ind", "Voice": "Act"}
    INF = {"VerbForm": "Inf", "Tense": "Pres", "Voice": "Act"}

    def test_irregular_standard_forms_survive(self):
        assert L.inflect("sum", "AUX", self.INF) == ["esse"]
        assert L.inflect("fero", "VERB", self.PRES3S) == ["fert"]
        assert L.inflect("eo", "VERB", self.PRES3S, attested="it") == ["it"]
        assert L.inflect("eo", "VERB", self.INF, attested="it") == ["ire"]

    def test_plautine_alternates_still_dropped(self):
        perf3 = {"Tense": "Past", "Person": "3", "Mood": "Ind", "Voice": "Act"}
        assert L.inflect("servo", "VERB", {**perf3, "Number": "Sing"}) == ["servavit"]
        assert L.inflect("servo", "VERB", {**perf3, "Number": "Plur"})[0] == "servaverunt"

    def test_cell_with_only_alternates_is_kept(self):
        assert "consilii" in L.inflect("consilium", "NOUN", {"Case": "Gen", "Number": "Sing"})

    def test_gloss_is_the_entry_of_the_lemma(self):
        assert L.gloss("iam", "ADV", "iam").startswith("now")             # not *eo* "go, walk"
        assert L.gloss("diu", "ADV", "diu").startswith("(for) a long")    # not *dies* "by day"
        assert L.gloss("dico", "VERB", "dico").startswith("say")          # before *dico* "dedicate"
        assert L.gloss("fides", "NOUN", "fide").startswith("faith")       # before *fides* "chord"
        assert L.gloss("sinus", "NOUN", "sinu").startswith("curved")      # 4th declension, not the bowl
        assert L.gloss("appello", "VERB", "appulsa").startswith("drive")  # appellere, not appellare
        assert L.gloss("tertius", "VERB", "tertia") == ""                 # no entry of that part of speech
        assert L.gloss("natus", "VERB", "nato") == ""                     # not a verb lemma
        assert L.gloss("", "NOUN") == "" and L.gloss("xyzzy", "NOUN", "xyzzy") == ""

    def test_gloss_when_the_paradigm_is_the_merged_one(self, monkeypatch):
        """Without per-entry generation the chosen paradigm names no entry: the most frequent entry's gloss."""
        monkeypatch.setattr(L, "_chosen", lambda lemma, ww_pos, attested: L._Entry(rows=()))
        L.gloss.cache_clear()
        try:
            assert L.gloss("dico", "VERB", "dicit").startswith("say")
        finally:
            L.gloss.cache_clear()

    def test_cell_spellings_for_typed_answers(self):
        """Second card review: consili / consilii and deorum / deum were marked wrong."""
        gen_sg, gen_pl = {"Case": "Gen", "Number": "Sing"}, {"Case": "Gen", "Number": "Plur"}
        assert set(L.cell_spellings("consilium", "NOUN", gen_sg, attested="consili")) == {"consilii", "consili"}
        assert L.cell_spellings("deus", "NOUN", gen_pl, attested="deorum") == ["deorum", "deum"]
        # an archaic variant that is another cell's textbook form is not accepted (deos, Acc Pl).
        # With the passage's form, as every caller passes it: latincy-lexicon 0.14.0 lists deus
        # as its own vocative too, and a form two cells share is kept only when attested.
        assert L.cell_spellings("deus", "NOUN", {"Case": "Nom", "Number": "Sing"}, attested="deus") == ["deus"]
        # the attested form's own cell: a tag without Degree / Tense lets in no other cell
        assert L.cell_spellings("altus", "ADJ", {"Case": "Gen", "Gender": "Fem", "Number": "Sing"},
                                attested="altae") == ["altae"]
        assert L.cell_spellings("supero", "VERB", {"VerbForm": "Inf", "Voice": "Act"},
                                attested="superare") == ["superare"]
        # Old Latin variants are not classical alternations
        assert L.cell_spellings("patientia", "NOUN", {"Case": "Abl", "Number": "Sing"},
                                attested="patientia") == ["patientia"]
        assert L.cell_spellings("puer", "NOUN", {"Case": "Acc", "Number": "Sing"}, attested="puerum") == ["puerum"]
        # a variant that is another cell's form is not accepted (amare, the infinitive)
        pres2s_pass = {"Tense": "Pres", "Person": "2", "Number": "Sing", "Mood": "Ind", "Voice": "Pass"}
        assert L.cell_spellings("amo", "VERB", pres2s_pass, attested="amaris") == ["amaris"]

    def test_facio_has_no_generated_personal_passive(self):
        """Second card review: a synopsis of facio asked for facior (the passive is fio)."""
        pres3s_pass = {**self.PRES3S, "Voice": "Pass"}
        assert L.inflect("facio", "VERB", pres3s_pass) == []
        assert L.reinflect("patefacio", "VERB", self.PRES3S, Voice="Pass") is None
        assert L.inflect("facio", "VERB", {"VerbForm": "Inf", "Tense": "Pres", "Voice": "Pass"}) == []
        assert L.inflect("efficio", "VERB", pres3s_pass) == ["efficitur"]      # -ficio is regular
        assert "factus" in {f for f, _ in L.paradigm("facio", "VERB")}         # participles stay


class TestEntrySelection:
    """Homograph entries are never merged (sweep 2026-12-04, C2): the entry
    that generates the attested form, else the most frequent, else none."""

    @staticmethod
    def _entry(form: str, freq: str, declension: int, stems: tuple[str, ...]) -> L._Entry:
        row = (form, (("Case", "Nom"), ("Number", "Sing")), False)
        return L._Entry((row,), freq, "", declension, stems)

    def test_attested_form_wins_over_frequency(self):
        say, dedicate = self._entry("dicit", "A", 3, ("dic", "dic")), self._entry("dicat", "B", 1, ("dic", "dic"))
        assert L._select((dedicate, say), None) is say
        assert L._select((dedicate, say), "dicat") is dedicate

    def test_a_tie_between_two_words_is_not_guessed(self):
        v, vir = self._entry("vem", "A", 3, ("vis", "v")), self._entry("virem", "A", 3, ("vis", "vir"))
        assert L._select((v, vir), None) is None
        assert L._select((), None) is None

    def test_a_tie_within_one_word_takes_the_first(self):
        a = self._entry("collatum", "A", 3, ("confer", "confer", "contul", "collat"))
        b = self._entry("conlatum", "A", 3, ("confer", "confer", "contul", "conlat"))
        assert L._select((a, b), None) is a

    def test_rows_a_word_does_not_have(self):
        act = {"Voice": "Act", "VerbForm": "Fin"}
        assert not L._real_row({"verb_kind": "DEP"}, act)                       # abutis, loquis
        assert L._real_row({"verb_kind": "DEP"}, {"Voice": "Pass", "VerbForm": "Fin"})
        assert L._real_row({"verb_kind": "DEP"}, {"Voice": "Act", "VerbForm": "Part"})   # loquens
        assert L._real_row({"verb_kind": "TRANS"}, act)
        assert not L._real_row({"stem3": "", "stem4": ""}, {"Degree": "Cmp"})    # romanus: "oribus"
        assert not L._real_row({"stem3": "", "stem4": ""}, {"Degree": "Sup"})    # "mis"
        assert L._real_row({"stem3": "maj", "stem4": "maxi"}, {"Degree": "Sup"})


@needs_lexicon
class TestSweepLexicon:
    """Sweep 2026-12-04, C1-C3 and C10, against the installed lexicon."""

    def test_principal_parts_respect_the_part_of_speech(self):
        assert L.principal_parts("furor", "NOUN", attested="furor") == "furor, furoris, m."   # not furari
        assert L.principal_parts("furor", "VERB") == "furor, furari, furatus sum"
        assert L.principal_parts("rex", "VERB") is None

    def test_principal_parts_follow_the_attested_entry(self):
        assert L.principal_parts("dico", "VERB") == "dico, dicere, dixi, dictum"
        assert L.principal_parts("dico", "VERB", attested="dico") == "dico, dicere, dixi, dictum"
        assert L.principal_parts("dico", "VERB", attested="dicavit") == "dico, dicare, dicavi, dicatum"

    def test_one_entry_per_paradigm(self):
        base = {"Person": "1", "Number": "Sing", "Mood": "Ind", "Voice": "Act"}
        assert L.inflect("dico", "VERB", {**base, "Tense": "Imp"}, attested="dico") == ["dicebam"]   # not dicabam
        assert L.inflect("dico", "VERB", {**base, "Tense": "Past"}, attested="dico") == ["dixi"]
        plur = {**base, "Number": "Plur"}
        assert L.inflect("desum", "VERB", {**plur, "Tense": "Imp"}, attested="desumus") == ["deeramus"]
        forms = {f for f, _ in L.paradigm("tempus", "NOUN")}
        assert "temporis" in forms and "tempi" not in forms

    def test_deponents_have_no_active_finite_forms(self):
        cell = {"Person": "2", "Number": "Sing", "Mood": "Ind", "Tense": "Pres", "VerbForm": "Fin"}
        assert L.inflect("abutor", "VERB", {**cell, "Voice": "Act"}) == []       # no "abutis"
        assert "abuteris" in L.inflect("abutor", "VERB", {**cell, "Voice": "Pass"})
        assert L.entry_info("loquor", "VERB")["verb_kind"] == "DEP"
        assert "loquens" in L.inflect("loquor", "VERB", {"VerbForm": "Part", "Tense": "Pres", "Voice": "Act",
                                                         "Case": "Nom", "Number": "Sing"})

    def test_no_comparison_from_empty_stems(self):
        forms = {f for f, _ in L.paradigm("romanus", "ADJ", include_alternates=True)}
        assert "romanis" in forms and not forms & {"oribus", "mis", "ma"}
        cell = {"Case": "Gen", "Number": "Sing", "Gender": "Masc"}
        assert L.inflect("magnus", "ADJ", {**cell, "Degree": "Sup"}) == ["maximi"]
        assert L.inflect("magnus", "ADJ", {**cell, "Degree": "Pos"}) == ["magni"]

    def test_entry_info(self):
        assert L.entry_info("fides", "NOUN", "fidem")["declension"] == 5
        assert L.entry_info("nusquamverbum", "NOUN") == {}
