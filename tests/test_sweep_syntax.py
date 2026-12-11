"""Syntax types against the parses la_core_web_lg actually gave (card sweep
2026-12-04, section D): a wrong arc is skipped, the sound sentence beside it
still makes its card. Rows are the model's output, wrong tags and all."""
from __future__ import annotations

import random

import pytest

from latincy_learn import syntax as syn
from latincy_learn.bank import serialize_exercise
from latincy_learn.data import lexicon as lx
from latincy_learn.exercises.case_function import classify
from latincy_learn.generation import _relation_pairs, make_dep_click_exercise
from latincy_learn.textbook import (
    make_case_function_exercise,
    make_relative_pronoun_exercise,
    make_wh_question_exercise,
    make_word_order_exercise,
)
from latincy_learn.textbook_rewrite import (
    make_participle_rewrite_exercise,
    make_relative_rewrite_exercise,
)
from tests.conftest import make_parsed

needs_lexicon = pytest.mark.skipif(not lx.available(), reason="latincy-lexicon not installed")


def _fin(number: str = "Sing", person: str = "3", mood: str = "Ind", voice: str = "Act", tense: str = "Pres") -> str:
    return f"Mood={mood}|Number={number}|Person={person}|Tense={tense}|VerbForm=Fin|Voice={voice}"


def _n(case: str, gender: str = "Masc", number: str = "Sing") -> str:
    return f"Case={case}|Gender={gender}|Number={number}"


AUX = "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin"
PART = "Aspect=Perf|Case=Nom|Gender=Masc|Number=Sing|VerbForm=Part|Voice=Pass"

SWEEP: dict[str, list[tuple]] = {
    # an `orphan` arc (the gapped verb): nothing in the sentence is asked
    "garumna": [
        ("Gallos", "gallus", "PROPN", _n("Acc", number="Plur"), "root", None, "NORP"),
        ("ab", "ab", "ADP", "", "case", 2, ""),
        ("Aquitanis", "aquitani", "ADJ", _n("Abl", number="Plur"), "nmod", 0, ""),
        ("Garumna", "Garumna", "PROPN", _n("Abl"), "orphan", 0, "LOC"),
        ("flumen", "flumen", "NOUN", _n("Acc", "Neut"), "appos", 3, ""),
        (",", ",", "PUNCT", "", "punct", 11, ""),
        ("a", "ab", "ADP", "", "case", 7, ""),
        ("Belgis", "Belgae", "PROPN", _n("Abl", number="Plur"), "obl", 11, "NORP"),
        ("Matrona", "matrona", "NOUN", _n("Nom", "Fem"), "nsubj", 11, "LOC"),
        ("et", "et", "CCONJ", "", "cc", 10, ""),
        ("Sequana", "Sequana", "PROPN", _n("Nom", "Fem"), "conj", 8, ""),
        ("diuidit", "diuido", "VERB", _fin(), "acl:relcl", 0, ""),
        (".", ".", "PUNCT", "", "punct", 0, ""),
    ],
    # the interrogative determiner filed as a second object; a pronoun object
    "finem": [
        ("quem", "qui", "DET", _n("Acc"), "obj", 5, ""),
        ("ad", "ad", "ADP", "", "case", 2, ""),
        ("finem", "finis", "NOUN", _n("Acc"), "obl", 5, ""),
        ("sese", "sui", "PRON", "Case=Acc|Number=Sing|Person=3", "obj", 5, ""),
        ("effrenata", "effreno", "VERB", PART.replace("Masc", "Fem"), "acl", 6, ""),
        ("iactabit", "iacto", "VERB", _fin(tense="Fut"), "root", None, ""),
        ("audacia", "audacia", "NOUN", _n("Nom", "Fem"), "nsubj", 5, ""),
        ("?", "?", "PUNCT", "", "punct", 5, ""),
    ],
    # "objects" with no case and in the nominative; a genitive on a pronoun
    "ora": [
        ("nihil", "nihil", "PRON", "Gender=Neut|Number=Sing", "obj", 5, ""),
        ("horum", "hic", "DET", _n("Gen", "Neut", "Plur"), "nmod", 0, ""),
        ("ora", "os", "NOUN", _n("Nom", "Neut", "Plur"), "obj", 5, ""),
        ("uoltus", "uultus", "NOUN", _n("Nom", number="Plur"), "conj", 2, ""),
        ("que", "que", "CCONJ", "", "cc", 2, ""),
        ("mouerunt", "moueo", "VERB", _fin("Plur", tense="Past"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 5, ""),
    ],
    # a relative hung on a word it does not agree with
    "proxima": [
        ("quid", "quis", "SCONJ", "", "obj", 6, ""),
        ("proxima", "proximus", "ADJ", _n("Nom", "Fem"), "amod", 0, ""),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("quos", "qui", "PRON", _n("Acc", number="Plur"), "obj", 4, ""),
        ("conuocaueris", "conuoco", "VERB", _fin(person="2", tense="Fut"), "acl:relcl", 1, ""),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("arbitraris", "arbitror", "VERB", _fin(person="2", voice="Pass"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 6, ""),
    ],
    # an adjective "modifying" a verb
    "superior": [
        ("semper", "semper", "ADV", "", "advmod", 1, ""),
        ("discessit", "discedo", "VERB", _fin(tense="Past"), "root", None, ""),
        ("superior", "superior", "ADJ", _n("Nom", "Fem"), "amod", 1, ""),
        (".", ".", "PUNCT", "", "punct", 1, ""),
    ],
    # maximi (sing.) on deorum (plur.); the predicate noun filed as an appositive
    "iouis": [
        ("Perseus", "Perseus", "PROPN", _n("Nom"), "root", None, "PERSON"),
        ("filius", "filius", "NOUN", _n("Nom"), "appos", 0, ""),
        ("erat", "sum", "AUX", AUX, "cop", 3, ""),
        ("Iouis", "Iuppiter", "PROPN", _n("Gen"), "nmod", 1, "PERSON"),
        (",", ",", "PUNCT", "", "punct", 6, ""),
        ("maximi", "magnus", "ADJ", _n("Gen"), "amod", 6, ""),
        ("deorum", "deus", "NOUN", _n("Gen", number="Plur"), "conj", 3, ""),
        (";", ";", "PUNCT", "", "punct", 0, ""),
    ],
    # irae (nom. pl.) tagged genitive; both adjectives on the wrong noun
    "irae": [
        ("Tantaene", "tantaene", "ADJ", _n("Nom", "Fem"), "amod", 1, "PERSON"),
        ("animis", "animus", "NOUN", _n("Dat", number="Plur"), "root", None, ""),
        ("caelestibus", "caelestis", "ADJ", _n("Abl", "Fem", "Plur"), "amod", 3, ""),
        ("irae", "ira", "NOUN", _n("Gen", "Fem"), "nmod", 1, ""),
        (".", ".", "PUNCT", "", "punct", 3, ""),
    ],
    # a connecting relative as the "object" of a passive verb
    "iuno": [
        ("quam", "qui", "PRON", _n("Acc", "Fem"), "obj", 2, ""),
        ("Iuno", "Iuno", "PROPN", _n("Nom", "Fem"), "nsubj:pass", 2, "PERSON"),
        ("fertur", "fero", "VERB", _fin(voice="Pass"), "root", None, ""),
        ("coluisse", "colo", "VERB", "Aspect=Perf|VerbForm=Inf|Voice=Act", "xcomp", 2, ""),
        ("Samo", "Samos", "PROPN", _n("Abl", "Fem"), "obl", 3, "LOC"),
        (";", ";", "PUNCT", "", "punct", 2, ""),
    ],
    "causa": [
        ("Qua", "qui", "PRON", _n("Abl", "Fem"), "acl", 2, ""),
        ("de", "de", "ADP", "", "case", 2, ""),
        ("causa", "causa", "NOUN", _n("Abl", "Fem"), "advcl", 7, ""),
        ("Heluetii", "Heluetius", "PROPN", _n("Nom", number="Plur"), "nsubj", 7, "NORP"),
        ("reliquos", "reliquus", "DET", _n("Acc", number="Plur"), "amod", 5, ""),
        ("Gallos", "gallus", "PROPN", _n("Acc", number="Plur"), "obj", 7, "NORP"),
        ("uirtute", "uirtus", "NOUN", _n("Abl", "Fem"), "obl", 7, ""),
        ("praecedunt", "praecedo", "VERB", _fin("Plur"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 7, ""),
    ],
    # the main verb is subjunctive (a clause cut loose by the sentence splitter)
    "deos": [
        ("dum", "dum", "SCONJ", "", "mark", 1, ""),
        ("conderet", "condo", "VERB", _fin(mood="Sub", tense="Past"), "advcl", 4, ""),
        ("urbem", "urbs", "NOUN", _n("Acc", "Fem"), "obj", 1, ""),
        (",", ",", "PUNCT", "", "punct", 1, ""),
        ("inferret", "infero", "VERB", _fin(mood="Sub", tense="Past"), "root", None, ""),
        ("que", "que", "CCONJ", "", "cc", 4, ""),
        ("deos", "deus", "NOUN", _n("Acc", number="Plur"), "obj", 4, ""),
        ("Latio", "Latium", "PROPN", _n("Dat", "Neut"), "obl", 4, "LOC"),
        (".", ".", "PUNCT", "", "punct", 4, ""),
    ],
    # a plural "subject" of a singular verb, with its preposition; an ablative "object"
    "maria": [
        ("arcebat", "arceo", "VERB", _fin(tense="Past"), "root", None, ""),
        ("longe", "longe", "ADV", "", "advmod", 0, ""),
        ("Latio", "Latium", "PROPN", _n("Abl", "Neut"), "obj", 0, "LOC"),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("maria", "mare", "NOUN", _n("Nom", "Neut", "Plur"), "nsubj", 0, ""),
        ("omnia", "omnis", "DET", _n("Acc", "Neut", "Plur"), "det", 4, ""),
        ("circum", "circum", "ADP", "", "advmod", 4, ""),
        (".", ".", "PUNCT", "", "punct", 0, ""),
    ],
    # the predicate nominative filed as a second subject
    "auus": [
        ("auus", "auus", "NOUN", _n("Nom"), "nsubj:pass", 3, ""),
        ("eius", "is", "PRON", _n("Gen"), "det", 0, ""),
        ("Acrisius", "Acrisius", "PROPN", _n("Nom"), "nsubj:pass", 3, "PERSON"),
        ("appellabatur", "appello", "VERB", _fin(voice="Pass", tense="Past"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 3, ""),
    ],
    # cum + subjunctive tagged as the preposition
    "patria": [
        ("qui", "qui", "PRON", _n("Nom"), "nsubj", 8, ""),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("cum", "cum", "ADP", "", "case", 3, ""),
        ("patria", "patria", "NOUN", _n("Abl", "Fem"), "obl", 4, ""),
        ("pulsus", "pello", "VERB", PART, "advcl", 8, ""),
        ("esset", "sum", "AUX", "Mood=Sub|Number=Sing|Person=3|Tense=Past|VerbForm=Fin", "aux:pass", 4, ""),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("numquam", "numquam", "ADV", "", "advmod", 8, ""),
        ("destitit", "desisto", "VERB", _fin(tense="Past"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 8, ""),
    ],
    # sound: a real cum + ablative; two accusatives on one verb
    "matre": [
        ("Comprehendit", "comprehendo", "VERB", _fin(tense="Past"), "root", None, ""),
        ("igitur", "igitur", "PART", "", "discourse", 0, ""),
        ("Perseum", "Perseus", "PROPN", _n("Acc"), "obj", 0, "PERSON"),
        ("adhuc", "adhuc", "ADV", "", "advmod", 4, ""),
        ("infantem", "infans", "NOUN", _n("Acc"), "obj", 0, ""),
        (",", ",", "PUNCT", "", "punct", 12, ""),
        ("et", "et", "CCONJ", "", "cc", 12, ""),
        ("cum", "cum", "ADP", "", "case", 8, ""),
        ("matre", "mater", "NOUN", _n("Abl", "Fem"), "obl", 12, ""),
        ("in", "in", "ADP", "", "case", 10, ""),
        ("arca", "arca", "NOUN", _n("Abl", "Fem"), "obl", 12, ""),
        ("lignea", "ligneus", "ADJ", _n("Abl", "Fem"), "amod", 10, ""),
        ("inclusit", "includo", "VERB", _fin(tense="Past"), "conj", 0, ""),
        (".", ".", "PUNCT", "", "punct", 0, ""),
    ],
    # sound: the subject of a copular clause; predicate noun with its subject
    "belgae": [
        ("Horum", "hic", "DET", _n("Gen", number="Plur"), "nmod", 1, ""),
        ("fortissimi", "fortis", "ADJ", _n("Nom", number="Plur"), "root", None, ""),
        ("sunt", "sum", "AUX", AUX.replace("Sing", "Plur"), "cop", 1, ""),
        ("Belgae", "Belgae", "PROPN", _n("Nom", number="Plur"), "nsubj", 1, "NORP"),
        (".", ".", "PUNCT", "", "punct", 1, ""),
    ],
    "rex": [
        ("Polydectes", "Polydectes", "PROPN", _n("Nom"), "nsubj", 1, "PERSON"),
        ("rex", "rex", "NOUN", _n("Nom"), "root", None, ""),
        ("erat", "sum", "AUX", AUX, "cop", 1, ""),
        (".", ".", "PUNCT", "", "punct", 1, ""),
    ],
    # the noun with the copula is the subject: no subject in view, no predicate
    "currus": [
        ("hic", "hic", "ADV", "", "advmod:lmod", 1, ""),
        ("currus", "currus", "NOUN", _n("Nom"), "root", None, ""),
        ("fuit", "sum", "AUX", AUX, "cop", 1, ""),
        (";", ";", "PUNCT", "", "punct", 1, ""),
    ],
    # a dative the parser calls oblique, beside an object: the indirect object
    "regi": [
        ("Danae", "Danae", "PROPN", _n("Nom", "Fem"), "nsubj", 3, "PERSON"),
        ("regi", "rex", "NOUN", _n("Dat"), "obl", 3, ""),
        ("gratias", "gratia", "NOUN", _n("Acc", "Fem", "Plur"), "obj", 3, ""),
        ("egit", "ago", "VERB", _fin(tense="Past"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 3, ""),
    ],
    "paret": [
        ("Puer", "puer", "NOUN", _n("Nom"), "nsubj", 2, ""),
        ("magistro", "magister", "NOUN", _n("Dat"), "obl", 2, ""),
        ("paret", "pareo", "VERB", _fin(), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 2, ""),
    ],
    # ab attached to an accusative
    "italiam": [
        ("qui", "qui", "PRON", _n("Nom"), "nsubj", 5, ""),
        ("primus", "primus", "ADJ", _n("Nom"), "nmod", 0, ""),
        ("ab", "ab", "ADP", "", "case", 4, ""),
        ("oris", "ora", "NOUN", _n("Abl", "Fem", "Plur"), "nmod", 4, ""),
        ("Italiam", "Italia", "PROPN", _n("Acc", "Fem"), "obl", 1, "LOC"),
        ("uenit", "uenio", "VERB", _fin(), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 5, ""),
    ],
    # quod (conjunction) as a fronted "object"
    "dubitat": [
        ("si", "si", "SCONJ", "", "mark", 1, ""),
        ("uerum", "uerus", "ADJ", _n("Nom", "Neut"), "root", None, ""),
        ("est", "sum", "AUX", AUX, "cop", 1, ""),
        (",", ",", "PUNCT", "", "punct", 6, ""),
        ("quod", "quod", "SCONJ", "", "obj", 6, ""),
        ("nemo", "nemo", "PRON", "Case=Nom", "nsubj", 6, ""),
        ("dubitat", "dubito", "VERB", _fin(), "csubj", 1, ""),
        (".", ".", "PUNCT", "", "punct", 1, ""),
    ],
    # an accusative participle as the "subject" of a first-person verb
    "habemus": [
        ("habemus", "habeo", "VERB", _fin("Plur", "1"), "root", None, ""),
        ("senatus", "senatus", "NOUN", _n("Gen"), "nmod", 2, ""),
        ("consultum", "consulo", "VERB", PART.replace("Nom", "Acc").replace("Masc", "Neut"), "nsubj", 0, ""),
        ("in", "in", "ADP", "", "case", 4, ""),
        ("te", "tu", "PRON", "Case=Acc|Number=Sing|Person=2", "obl", 0, ""),
        (".", ".", "PUNCT", "", "punct", 0, ""),
    ],
    # sound: a deponent's object; an accusative subject of an infinitive
    "sequitur": [
        ("Caesar", "Caesar", "PROPN", _n("Nom"), "nsubj", 2, "PERSON"),
        ("hostes", "hostis", "NOUN", _n("Acc", number="Plur"), "obj", 2, ""),
        ("sequitur", "sequor", "VERB", _fin(voice="Pass"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 2, ""),
    ],
    "teneri": [
        ("coniurationem", "coniuratio", "NOUN", _n("Acc", "Fem"), "nsubj:pass", 1, ""),
        ("teneri", "teneo", "VERB", "Aspect=Imp|VerbForm=Inf|Voice=Pass", "ccomp", 2, ""),
        ("uides", "uideo", "VERB", _fin(person="2"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 2, ""),
    ],
    # ille "subject" of a first-person verb
    "faciam": [
        ("tum", "tum", "ADV", "", "advmod", 3, ""),
        ("ille", "ille", "DET", _n("Nom"), "nsubj", 3, ""),
        (",", ",", "PUNCT", "", "punct", 1, ""),
        ("faciam", "facio", "VERB", _fin(person="1", tense="Fut"), "ccomp", 5, ""),
        (",", ",", "PUNCT", "", "punct", 3, ""),
        ("inquit", "inquam", "VERB", _fin(), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 5, ""),
    ],
    # the noun of "ad effeminandos animos" as the object of the verb
    "animos": [
        ("ea", "is", "PRON", _n("Acc", "Neut", "Plur"), "obj", 6, ""),
        ("quae", "qui", "PRON", _n("Nom", "Neut", "Plur"), "nsubj", 5, ""),
        ("ad", "ad", "ADP", "", "case", 3, ""),
        ("effeminandos", "effemino", "VERB", "Case=Acc|Gender=Masc|Number=Plur|VerbForm=Gdv|Voice=Pass", "nmod", 4, ""),
        ("animos", "animus", "NOUN", _n("Acc", number="Plur"), "obj", 5, ""),
        ("pertinent", "pertineo", "VERB", _fin("Plur"), "acl:relcl", 0, ""),
        ("important", "importo", "VERB", _fin("Plur"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 6, ""),
    ],
    # a coordinated genitive filed as the first one's modifier
    "achilli": [
        ("reliquias", "reliquiae", "NOUN", _n("Acc", "Fem", "Plur"), "obj", 5, ""),
        ("Danaum", "Danai", "PROPN", _n("Gen", number="Plur"), "nmod", 0, "PERSON"),
        ("atque", "atque", "CCONJ", "", "cc", 3, ""),
        ("immitis", "immitis", "ADJ", _n("Gen"), "conj", 1, ""),
        ("Achilli", "Achilles", "PROPN", _n("Gen"), "nmod", 1, "PERSON"),
        ("arcebat", "arceo", "VERB", _fin(tense="Past"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 5, ""),
    ],
    # the clause hangs on flumine (neuter); the masculine antecedent is its name
    "rheno": [
        ("una", "unus", "NUM", _n("Abl", "Fem"), "root", None, ""),
        ("ex", "ex", "ADP", "", "case", 2, ""),
        ("parte", "pars", "NOUN", _n("Abl", "Fem"), "nmod", 0, ""),
        ("flumine", "flumen", "NOUN", _n("Abl", "Neut"), "nmod", 0, ""),
        ("Rheno", "Rhenus", "PROPN", _n("Abl"), "flat", 3, "LOC"),
        ("latissimo", "latus", "ADJ", _n("Abl"), "amod", 4, ""),
        (",", ",", "PUNCT", "", "punct", 12, ""),
        ("qui", "qui", "PRON", _n("Nom"), "nsubj", 12, ""),
        ("agrum", "ager", "NOUN", _n("Acc"), "obj", 12, ""),
        ("Heluetium", "heluetius", "ADJ", _n("Acc"), "amod", 8, "NORP"),
        ("a", "ab", "ADP", "", "case", 11, ""),
        ("Germanis", "Germanus", "PROPN", _n("Abl", number="Plur"), "obl", 12, "NORP"),
        ("diuidit", "diuido", "VERB", _fin(), "acl:relcl", 3, ""),
        (";", ";", "PUNCT", "", "punct", 0, ""),
    ],
    # a coordinated noun between "antecedent" and pronoun
    "lacu": [
        ("tertia", "tertius", "ADJ", _n("Abl", "Fem"), "nmod", 1, ""),
        ("lacu", "lacus", "NOUN", _n("Abl"), "root", None, ""),
        ("Lemanno", "Lemannus", "PROPN", _n("Acc"), "flat", 1, "LOC"),
        ("et", "et", "CCONJ", "", "cc", 4, ""),
        ("flumine", "flumen", "NOUN", _n("Abl", "Neut"), "conj", 2, ""),
        ("Rhodano", "Rhodanus", "PROPN", _n("Abl"), "flat", 4, "LOC"),
        (",", ",", "PUNCT", "", "punct", 12, ""),
        ("qui", "qui", "PRON", _n("Nom"), "nsubj", 12, ""),
        ("prouinciam", "prouincia", "NOUN", _n("Acc", "Fem"), "obj", 12, ""),
        ("nostram", "noster", "DET", _n("Acc", "Fem"), "det", 8, ""),
        ("ab", "ab", "ADP", "", "case", 11, ""),
        ("Heluetiis", "Heluetius", "PROPN", _n("Abl", number="Plur"), "obl", 12, "NORP"),
        ("diuidit", "diuido", "VERB", _fin(), "acl:relcl", 1, ""),
        (".", ".", "PUNCT", "", "punct", 1, ""),
    ],
    # the clause hung on me (no gender) instead of aram
    "aram": [
        ("simul", "simul", "ADV", "", "advmod", 4, ""),
        ("me", "ego", "PRON", "Case=Acc|Number=Sing|Person=1", "obj", 4, ""),
        ("ad", "ad", "ADP", "", "case", 3, ""),
        ("aram", "ara", "NOUN", _n("Acc", "Fem"), "obl", 4, ""),
        ("adduxit", "adduco", "VERB", _fin(tense="Past"), "root", None, ""),
        (",", ",", "PUNCT", "", "punct", 9, ""),
        ("apud", "apud", "ADP", "", "case", 7, ""),
        ("quam", "qui", "PRON", _n("Acc", "Fem"), "obl", 9, ""),
        ("sacrificare", "sacrifico", "VERB", "Aspect=Imp|VerbForm=Inf|Voice=Act", "advcl", 9, ""),
        ("instituerat", "instituo", "VERB", _fin(tense="Pqp"), "acl:relcl", 1, ""),
        (".", ".", "PUNCT", "", "punct", 4, ""),
    ],
    # a relative clause inside an ut-clause, the main clause after it
    "philippum": [
        ("Nam", "nam", "PART", "", "root", None, ""),
        ("ut", "ut", "SCONJ", "", "mark", 2, ""),
        ("omittam", "omitto", "VERB", _fin(person="1", mood="Sub"), "punct", 0, ""),
        ("Philippum", "Philippus", "PROPN", _n("Acc"), "obj", 2, "PERSON"),
        (",", ",", "PUNCT", "", "punct", 8, ""),
        ("quem", "qui", "PRON", _n("Acc"), "obj", 8, ""),
        ("absens", "absum", "VERB", "Aspect=Imp|Case=Nom|Gender=Masc|Number=Sing|VerbForm=Part|Voice=Act", "advcl", 8, ""),
        ("hostem", "hostis", "NOUN", _n("Acc"), "obj", 8, ""),
        ("reddidit", "reddo", "VERB", _fin(tense="Past"), "acl:relcl", 3, ""),
        ("Romanis", "romanus", "ADJ", _n("Dat", number="Plur"), "obl", 8, "NORP"),
        (",", ",", "PUNCT", "", "punct", 12, ""),
        ("rex", "rex", "NOUN", _n("Nom"), "punct", 0, ""),
        ("Antiochus", "Antiochus", "PROPN", _n("Nom"), "conj", 0, "LOC"),
        ("fuit", "sum", "AUX", AUX.replace("Pres", "Past"), "cop", 12, ""),
        (".", ".", "PUNCT", "", "punct", 12, ""),
    ],
    # sound: the relative clause ends the sentence
    "pestem": [
        ("oportebat", "oportet", "VERB", _fin(tense="Past"), "root", None, ""),
        ("in", "in", "ADP", "", "case", 2, ""),
        ("te", "tu", "PRON", "Case=Abl|Number=Sing|Person=2", "obl", 3, ""),
        ("conferri", "confero", "VERB", "Aspect=Imp|VerbForm=Inf|Voice=Pass", "ccomp", 0, ""),
        ("pestem", "pestis", "NOUN", _n("Acc", "Fem"), "nsubj:pass", 3, ""),
        ("quam", "qui", "PRON", _n("Acc", "Fem"), "obj", 7, ""),
        ("tu", "tu", "PRON", "Case=Nom|Number=Sing|Person=2", "nsubj", 7, ""),
        ("machinaris", "machinor", "VERB", _fin(person="2", voice="Pass"), "acl:relcl", 4, ""),
        (".", ".", "PUNCT", "", "punct", 0, ""),
    ],
    # sound, with a split enclitic in the sentence
    "germanis": [
        ("Belgae", "Belgae", "PROPN", _n("Nom", number="Plur"), "nsubj", 1, "NORP"),
        ("fortissimi", "fortis", "ADJ", _n("Nom", number="Plur"), "root", None, ""),
        ("sunt", "sum", "AUX", AUX.replace("Sing", "Plur"), "cop", 1, ""),
        ("proximi", "proximus", "ADJ", _n("Nom", number="Plur"), "conj", 1, ""),
        ("que", "que", "CCONJ", "", "cc", 3, ""),
        ("sunt", "sum", "AUX", AUX.replace("Sing", "Plur"), "cop", 3, ""),
        ("Germanis", "Germanus", "PROPN", _n("Dat", number="Plur"), "obl", 3, "NORP"),
        (",", ",", "PUNCT", "", "punct", 11, ""),
        ("qui", "qui", "PRON", _n("Nom", number="Plur"), "nsubj", 11, ""),
        ("trans", "trans", "ADP", "", "case", 10, ""),
        ("Rhenum", "Rhenus", "PROPN", _n("Acc"), "obl", 11, "LOC"),
        ("incolunt", "incolo", "VERB", _fin("Plur"), "acl:relcl", 6, ""),
        (".", ".", "PUNCT", "", "punct", 1, ""),
    ],
    # sound: an adverbial clause beside the main clause; two fronted objects
    "timebat": [
        ("Acrisius", "Acrisius", "PROPN", _n("Nom"), "nsubj", 9, "PERSON"),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("quod", "quod", "SCONJ", "", "mark", 4, ""),
        ("oraculum", "oraculum", "NOUN", _n("Acc", "Neut"), "obj", 4, ""),
        ("timebat", "timeo", "VERB", _fin(tense="Past"), "advcl", 9, ""),
        (",", ",", "PUNCT", "", "punct", 4, ""),
        ("puerum", "puer", "NOUN", _n("Acc"), "obj", 9, ""),
        ("in", "in", "ADP", "", "case", 8, ""),
        ("arca", "arca", "NOUN", _n("Abl", "Fem"), "obl", 9, ""),
        ("inclusit", "includo", "VERB", _fin(tense="Past"), "root", None, ""),
        (".", ".", "PUNCT", "", "punct", 9, ""),
    ],
    "fronted": [
        ("Arcam", "arca", "NOUN", _n("Acc", "Fem"), "obj", 2, ""),
        ("Danae", "Danae", "PROPN", _n("Nom", "Fem"), "nsubj", 2, "PERSON"),
        ("timebat", "timeo", "VERB", _fin(tense="Past"), "root", None, ""),
        (",", ",", "PUNCT", "", "punct", 6, ""),
        ("regem", "rex", "NOUN", _n("Acc"), "obj", 6, ""),
        ("Perseus", "Perseus", "PROPN", _n("Nom"), "nsubj", 6, "PERSON"),
        ("necauit", "neco", "VERB", _fin(tense="Past"), "conj", 2, ""),
        (".", ".", "PUNCT", "", "punct", 2, ""),
    ],
}

@pytest.fixture(scope="module")
def sweep():
    names = list(SWEEP)
    nlp, strings = make_parsed([SWEEP[n] for n in names])
    return nlp, dict(zip(names, strings))


def _pairs(sweep, name: str, relation: str) -> set[tuple[str, str]]:
    nlp, s = sweep
    doc = nlp(s[name])
    return {(doc[p].text, doc[a].text) for p, a in _relation_pairs(doc, relation)}


def _all(factory, sweep, name: str, seeds=range(12), **kw):
    nlp, s = sweep
    out = []
    for seed in seeds:
        random.seed(seed)
        ex = factory(nlp, s[name], **kw)
        if ex is not None:
            out.append(ex)
    return out


def _functions(sweep, name: str) -> dict[str, str | None]:
    nlp, s = sweep
    return {t.text: classify(t) for t in nlp(s[name])}


class TestDepClick:
    RELATIONS = ("nsubj", "obj", "iobj", "amod", "nmod", "acl:relcl")

    def test_orphan_sentence_is_not_asked(self, sweep):          # d5abb175
        assert all(not _pairs(sweep, "garumna", r) for r in self.RELATIONS)
        nlp, s = sweep
        assert make_dep_click_exercise(nlp, s["garumna"]) is None

    def test_interrogative_is_not_an_object(self, sweep):        # 67b70ace
        assert _pairs(sweep, "finem", "obj") == set()            # sese would bring quem as "also right"
        assert _pairs(sweep, "finem", "nsubj") == {("iactabit", "audacia")}

    def test_object_must_be_accusative(self, sweep):             # 42d463ea
        assert _pairs(sweep, "ora", "obj") == set()

    def test_no_object_of_a_passive_verb(self, sweep):           # bd8e7e2f
        assert _pairs(sweep, "iuno", "obj") == set()
        assert _pairs(sweep, "iuno", "nsubj") == {("fertur", "Iuno")}

    def test_deponent_keeps_its_object(self, sweep):
        assert _pairs(sweep, "sequitur", "obj") == {("sequitur", "hostes")}

    def test_object_inside_a_prepositional_phrase(self, sweep):  # regenerated 927482df
        assert _pairs(sweep, "animos", "obj") == {("important", "ea")}

    def test_subject_agrees_with_its_verb(self, sweep):
        assert _pairs(sweep, "maria", "nsubj") == set()          # maria … arcebat
        assert _pairs(sweep, "habemus", "nsubj") == set()        # a participle, accusative, 1st-person verb
        assert _pairs(sweep, "faciam", "nsubj") == set()         # ille faciam
        assert _pairs(sweep, "auus", "nsubj") == set()           # two subjects
        assert _pairs(sweep, "belgae", "nsubj") == set()         # the prompt is a verb; fortissimi is not
        assert _pairs(sweep, "sequitur", "nsubj") == {("sequitur", "Caesar")}

    def test_accusative_subject_of_an_infinitive(self, sweep):   # 0d9e632e stays
        assert _pairs(sweep, "teneri", "nsubj") == {("teneri", "coniurationem")}

    def test_adjective_needs_an_agreeing_noun(self, sweep):
        assert _pairs(sweep, "superior", "amod") == set()        # 08cfde8d: head is a verb
        assert _pairs(sweep, "iouis", "amod") == set()           # 5509813d: maximi / deorum
        assert _pairs(sweep, "irae", "amod") == set()            # 1efe4975
        assert _pairs(sweep, "matre", "amod") == {("lignea", "arca")}
        assert _pairs(sweep, "causa", "amod") == {("reliquos", "Gallos")}

    def test_relative_agrees_with_its_antecedent(self, sweep):
        assert _pairs(sweep, "proxima", "acl:relcl") == set()    # cf354d30
        assert _pairs(sweep, "aram", "acl:relcl") == set()       # me has no gender
        assert _pairs(sweep, "lacu", "acl:relcl") == set()       # a coordinated noun between
        assert _pairs(sweep, "rheno", "acl:relcl") == set()      # flumine is not what qui agrees with
        assert _pairs(sweep, "pestem", "acl:relcl") == {("quam", "pestem")}
        assert _pairs(sweep, "germanis", "acl:relcl") == {("qui", "Germanis")}

    def test_genitive_is_asked_of_a_noun(self, sweep):
        assert _pairs(sweep, "ora", "nmod") == set()             # "Whose nihil?"
        assert _pairs(sweep, "irae", "nmod") == set()            # regenerated c2934ed1
        assert _pairs(sweep, "achilli", "nmod") == {("reliquias", "Danaum")}
        assert _pairs(sweep, "iouis", "nmod") == {("filius", "Iouis")}

    def test_untagged_tokens_pass(self):
        """dep_click needs the syntax layer only: with no features to check
        against, an arc is taken as given."""
        nlp, s = make_parsed([[
            ("Marcus", "Marcus", "PROPN", "", "nsubj", 2, ""), ("Iuliam", "Iulia", "PROPN", "", "obj", 2, ""),
            ("amat", "amo", "VERB", "", "root", None, ""),
        ]])
        doc = nlp(s[0])
        assert _relation_pairs(doc, "nsubj") == [(2, 0)] and _relation_pairs(doc, "obj") == [(2, 1)]


class TestWhQuestion:
    def test_no_second_interrogative(self, sweep):
        assert _all(make_wh_question_exercise, sweep, "iuno") == []      # 842644c1 "Quis quam fertur …"
        assert _all(make_wh_question_exercise, sweep, "causa") == []     # eefbad4a "Quem qua de causa …"
        assert _all(make_wh_question_exercise, sweep, "finem") == []     # the sentence is a question

    def test_main_verb_must_be_indicative(self, sweep):                  # d2981bb6
        assert _all(make_wh_question_exercise, sweep, "deos") == []

    def test_subject_agrees_and_holds_no_preposition(self, sweep):       # ba5b8c47
        assert _all(make_wh_question_exercise, sweep, "maria") == []
        nlp, s = make_parsed([[r if r[0] != "arcebat" else (r[0], r[1], r[2], _fin("Plur", tense="Past"), *r[4:])
                               for r in SWEEP["maria"]]])
        assert _all(make_wh_question_exercise, (nlp, {"m": s[0]}), "m") == []   # agreeing, "circum" still inside

    def test_adverbial_clause_is_left_out_of_the_question(self, sweep):
        got = {(q._question, q.answer) for q in _all(make_wh_question_exercise, sweep, "timebat", seeds=range(30))}
        assert got == {("Quis puerum in arca inclusit?", "Acrisius"), ("Quem Acrisius in arca inclusit?", "puerum")}

    def test_sound_sentence_still_asked(self, sweep):
        got = {(q._question, q.answer) for q in _all(make_wh_question_exercise, sweep, "matre")}
        assert ("Quem comprehendit igitur adhuc infantem, et cum matre in arca lignea inclusit?", "Perseum") in got
        assert _all(make_wh_question_exercise, sweep, "garumna") == []   # orphan


class TestCaseFunction:
    def test_two_subjects_are_not_keyed(self, sweep):                    # 24ac3498
        got = _functions(sweep, "auus")
        assert got["auus"] is None and got["Acrisius"] is None

    def test_copula_under_an_appositive(self, sweep):                    # cee57f72
        got = _functions(sweep, "iouis")
        assert got["filius"] is None and got["Iouis"] == "genitive_modifier"

    def test_cum_with_the_subjunctive_is_not_a_preposition(self, sweep):  # a53616d8
        assert _functions(sweep, "patria")["patria"] is None
        got = _functions(sweep, "matre")
        assert got["matre"] == "object_of_preposition" and got["arca"] == "object_of_preposition"

    def test_noun_its_adjective_disagrees_with(self, sweep):             # 868d7c86
        assert _functions(sweep, "irae")["irae"] is None

    def test_subject_of_a_copular_clause_is_the_subject(self, sweep):
        assert _functions(sweep, "belgae")["Belgae"] == "subject"
        got = _functions(sweep, "rex")
        assert (got["Polydectes"], got["rex"]) == ("subject", "predicate_nominative")
        assert _functions(sweep, "currus")["currus"] is None             # regenerated d2ecdbcc

    def test_two_accusatives_are_not_keyed(self, sweep):                 # regenerated 08a238b0
        got = _functions(sweep, "matre")
        assert got["Perseum"] is None and got["infantem"] is None
        assert _functions(sweep, "sequitur")["hostes"] == "direct_object"

    def test_dative_beside_an_object_is_not_keyed(self, sweep):
        got = _functions(sweep, "regi")
        assert got["regi"] is None and got["gratias"] == "direct_object"
        assert _functions(sweep, "paret")["magistro"] == "dative_other"

    def test_preposition_takes_its_case(self, sweep):
        assert _functions(sweep, "italiam")["Italiam"] is None           # ab + accusative
        assert _functions(sweep, "animos")["animos"] == "object_of_preposition"   # ad effeminandos animos

    def test_object_checks(self, sweep):
        assert _functions(sweep, "maria")["Latio"] is None               # an ablative "object"
        assert _functions(sweep, "maria")["maria"] is None               # a plural "subject" of arcebat

    def test_orphan_sentence_makes_no_card(self, sweep):
        assert _all(make_case_function_exercise, sweep, "garumna") == []
        assert _all(make_case_function_exercise, sweep, "matre") != []


class TestWordOrder:
    def test_pronoun_object_is_not_marked(self, sweep):                  # 242bc4eb
        assert _all(make_word_order_exercise, sweep, "finem") == []

    def test_object_and_subject_must_be_sound(self, sweep):
        assert _all(make_word_order_exercise, sweep, "dubitat") == []    # 8c0f7d37: quod
        assert _all(make_word_order_exercise, sweep, "maria") == []      # 3f02517f: Latio; maria is no subject
        assert _all(make_word_order_exercise, sweep, "habemus") == []    # no expressed subject after all

    def test_every_fronted_object_is_accepted(self, sweep):
        exs = _all(make_word_order_exercise, sweep, "fronted")
        assert {e._tokens[e._answer] for e in exs} == {"Arcam", "regem"}
        ex = exs[0]
        assert ex.evaluate(0).correct and ex.evaluate(4).correct and ex.evaluate("regem").correct
        assert not ex.evaluate(1).correct
        assert serialize_exercise(ex, "word_order_001")["correct_indices"] == [0, 4]

    def test_long_sentence_is_skipped(self):
        filler = [("tum", "tum", "ADV", "", "advmod", 2, "")] * 24
        rows = SWEEP["fronted"][:2] + [SWEEP["fronted"][2]] + filler + [(".", ".", "PUNCT", "", "punct", 2, "")]
        nlp, s = make_parsed([rows, SWEEP["fronted"][:3] + [(".", ".", "PUNCT", "", "punct", 2, "")]])
        assert make_word_order_exercise(nlp, s[0]) is None
        assert make_word_order_exercise(nlp, s[1]) is not None


class TestRelativePronoun:
    def test_antecedent_is_the_agreeing_name(self, sweep):               # c5de4431
        ex, = _all(make_relative_pronoun_exercise, sweep, "rheno", seeds=[0])
        assert ex.answer == "qui" and ex._tokens[ex._antecedent] == "Rheno"

    def test_guessed_antecedents_are_skipped(self, sweep):
        assert _all(make_relative_pronoun_exercise, sweep, "lacu") == []      # ccbe61cc
        assert _all(make_relative_pronoun_exercise, sweep, "aram") == []      # 500ddc34
        assert _all(make_relative_pronoun_exercise, sweep, "proxima") == []   # a875ba52
        assert _all(make_relative_pronoun_exercise, sweep, "garumna") == []

    def test_sound_clause_still_asked(self, sweep):
        ex, = _all(make_relative_pronoun_exercise, sweep, "philippum", seeds=[0])
        assert ex.answer == "quem" and ex._tokens[ex._antecedent] == "Philippum"


class TestRelativeRewrite:
    def test_remainder_needs_a_finite_verb(self, sweep):                 # 94985c61, c830f896
        assert _all(make_relative_rewrite_exercise, sweep, "rheno") == []
        assert _all(make_relative_rewrite_exercise, sweep, "lacu") == []

    def test_clause_is_not_lifted_out_of_a_subordinate_clause(self, sweep):   # 715891db
        assert _all(make_relative_rewrite_exercise, sweep, "philippum") == []

    def test_sentence_final_clause_is_lifted(self, sweep):
        ex, = _all(make_relative_rewrite_exercise, sweep, "pestem", seeds=[0])
        assert " ".join(ex.present()["tokens"]) == "oportebat in te conferri pestem et eam tu machinaris ."

    def test_enclitic_written_on_its_word_is_right(self, sweep):         # c7b6b4e8
        ex, = _all(make_relative_rewrite_exercise, sweep, "germanis", seeds=[0])
        assert ex.evaluate("Belgae fortissimi sunt proximique sunt Germanis, qui trans Rhenum incolunt.").correct
        assert ex.evaluate("Belgae fortissimi sunt proximi que sunt Germanis qui trans Rhenum incolunt").correct
        assert not ex.evaluate("Belgae fortissimi sunt proximi sunt Germanis, qui trans Rhenum incolunt.").correct
        d = serialize_exercise(ex, "relative_rewrite_001")
        assert d["accepted"] == [
            "Belgae fortissimi sunt proximi que sunt Germanis, qui trans Rhenum incolunt.",
            "Belgae fortissimi sunt proximique sunt Germanis, qui trans Rhenum incolunt.",
        ]
        assert d["correct_answer"] == d["accepted"][0]                   # display unchanged


class TestParticipleRewrite:
    @needs_lexicon
    def test_ablative_singular_in_e(self, sweep):                        # C8, 7d99a176
        ex, = _all(make_participle_rewrite_exercise, sweep, "rheno", seeds=[0])
        assert lx.Orthography("diuidit").apply(ex.answer) == "diuidente"
        assert ex._want == {"Tense": "Pres", "Case": "Abl", "Number": "Sing"}
        assert ex._tokens[ex._antecedent] == "Rheno"
        assert not any(o.endswith("nti") for o in ex._options)

    def test_guessed_antecedent_is_skipped(self, sweep):                 # C8: "lacu" for "flumine Rhodano"
        assert _all(make_participle_rewrite_exercise, sweep, "lacu") == []


class TestHelpers:
    def test_orphan(self, sweep):
        nlp, s = sweep
        assert syn.has_orphan(nlp(s["garumna"])) and not syn.has_orphan(nlp(s["matre"]))

    def test_mood_reads_the_auxiliary(self, sweep):
        nlp, s = sweep
        doc = nlp(s["patria"])
        assert syn.mood(doc[4]) == "Sub" and syn.mood(doc[8]) == "Ind" and syn.mood(doc[3]) == ""

    def test_preposition_through_a_modifier(self, sweep):
        nlp, s = sweep
        doc = nlp(s["animos"])
        assert syn.preposition_of(doc[4]).text == "ad" and syn.preposition_of(doc[0]) is None
