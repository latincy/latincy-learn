"""Factories for the textbook morphology family.

form_production, transform, ending_cloze, principal_parts, principal_parts_extended (sentence-level)
and paradigm_sort (passage-level). Most of them generate forms with
latincy-lexicon (``data/lexicon.py``); each says what it does without it.
Registered in ``generation.py`` alongside the syntax family (``textbook.py``).
"""
from __future__ import annotations

import random
from typing import Any

from latincy_learn import display as dsp
from latincy_learn import findings
from latincy_learn import syntax as syn
from latincy_learn.data import lexicon as lx
from latincy_learn.exercises.ending_cloze import EndingClozeExercise
from latincy_learn.exercises.form_production import TARGET_FEATURES, FormProductionExercise
from latincy_learn.exercises.paradigm_sort import (
    DeclineTypedExercise,
    ParadigmSortExercise,
    SynopsisExercise,
)
from latincy_learn.exercises.principal_parts import PrincipalPartsExercise, PrincipalPartsExtendedExercise
from latincy_learn.exercises.wh_question import animacy_basis
from latincy_learn.exercises.transform import TransformExercise
from latincy_learn.generation import salience
from latincy_learn.text import fold
from latincy_learn.textbook import _weighted

_TENSES = ("Pres", "Imp", "Fut", "Past", "Pqp")
_CASES = ("Nom", "Gen", "Dat", "Acc", "Abl", "Voc")
_NUMBERS = ("Sing", "Plur")


def _feats(token: Any) -> dict[str, str]:
    """Token features in the generator's tense convention (see lx.canonical)."""
    return lx.canonical(syn.feats(token))


def _orth(orthography: Any, doc: Any) -> lx.Orthography:
    """The passage's orthography, else the sentence's as the learner sees it."""
    return orthography if orthography is not None else lx.Orthography(dsp.sentence_text(doc))


def _spell(form: str, model: str, orth: lx.Orthography) -> str:
    """A generated form in the passage's spelling, capitalized like ``model``."""
    form = orth.apply(form)
    if model[:1].isupper():
        return form[:1].upper() + form[1:]
    return form[:1].lower() + form[1:]


def _tag_checks(t: Any, target: dict[str, str]) -> bool:
    """The lexicon generates the token's own form in the cell ``target``.

    A cheap test of the model's tags and lemma: *abutere* read as active, a
    perfect subjunctive read as a future, a form of another word all fail
    it — and so does a lemma the lexicon lacks, which cannot be checked.
    """
    forms = lx.inflect(t.lemma_, t.pos_, target, attested=t.text, include_alternates=True)
    ok = fold(t.text) in {fold(x) for x in forms}
    if not ok and lx.available():
        findings.record(t, "feats" if forms else "lemma", "form_not_generated_in_tagged_cell",
                        {"cell": dict(target), "generated": forms[:4]})
    return ok


# Nouns whose real declension the lexicon's one entry does not give: vis
# (vim, vi; plural vires), locus (loci and loca), domus (second and fourth
# mixed), deus (di, dis; no "dee"), bos (boum, bobus), vas (vasa, vasorum),
# nemo (no plural), dea / filia (deabus, filiabus), castra (plural only).
# A known few, not a complete list: such nouns get no chart and no plural.
_IRREGULAR_NOUNS = frozenset({                                    # folded lemmas
    "uis", "locus", "domus", "deus", "bos", "uas", "nemo", "dea", "filia", "castra",
})
# Fifth-declension nouns with a full plural; the others get none (fiderum).
_FIFTH_WITH_PLURAL = frozenset({"res", "dies"})


def _no_plural(lemma: str, attested: str | None = None) -> bool:
    info = lx.entry_info(lemma, "NOUN", attested)
    return info.get("declension") == 5 and fold(lemma) not in _FIFTH_WITH_PLURAL


def _options(answer: str, distractors: list[str], n: int = 4) -> list[str] | None:
    """``answer`` + up to ``n - 1`` distinct distractors, shuffled; None if < 3."""
    seen = {fold(answer)}
    picks = [answer]
    for d in distractors:
        if d and fold(d) not in seen:
            seen.add(fold(d))
            picks.append(d)
        if len(picks) >= n:
            break
    if len(picks) < 3:
        return None
    random.shuffle(picks)
    return picks


# -- form production -----------------------------------------------------------


def _production_target(t: Any, f: dict[str, str]) -> dict[str, str] | None:
    """The features that single out ``t``'s form among its lemma's, or None
    when the lexicon is there and does not generate this form in this cell
    (a wrong tag or lemma: no fair target)."""
    features = {k: f[k] for k in TARGET_FEATURES[t.pos_] if k in f}
    if f.get("Tense") == "Fut" and f.get("Aspect") == "Perf":
        features["Aspect"] = "Perf"   # the future perfect: Tense alone would also accept the future
    readings = [feats for form, feats in lx.paradigm(t.lemma_, t.pos_, attested=t.text, include_alternates=True)
                if fold(form) == fold(t.text) and lx.matches(feats, features)]
    if not readings:
        # With no lexicon the tags stand unchecked; with one, a lemma it
        # lacks is as unverifiable as a form it does not generate here.
        return None if lx.available() else features
    if t.pos_ == "ADJ" and "Degree" not in features:
        # The model does not tag Degree; without it (magnus) Gen. Sing. would
        # accept magni, maioris and maximi alike. Read it off the lexicon.
        degrees = {r.get("Degree", "Pos") for r in readings}
        if len(degrees) != 1:
            return None
        features["Degree"] = degrees.pop()
    return features


def make_form_production_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    orthography: Any = None,
) -> FormProductionExercise | None:
    """Replace a verb / noun / adjective by ``(lemma)`` with its target features.

    Works without the lexicon (the passage form is the answer); with it,
    other spellings of the same cell are accepted and the lemma's paradigm
    rides along to diagnose wrong-but-real answers.
    """
    doc = nlp(sentence)
    orth = _orth(orthography, doc)
    candidates = []
    targets: dict[int, dict[str, str]] = {}
    for t in doc:
        pos = getattr(t, "pos_", "")
        keys = TARGET_FEATURES.get(pos)
        if not keys or pos == "PROPN":
            continue
        f = _feats(t)
        if pos in ("VERB", "AUX") and not ("Tense" in f and "Person" in f):
            continue
        if pos in ("NOUN", "ADJ") and "Case" not in f:
            continue
        lemma = str(getattr(t, "lemma_", "") or "")
        if not lemma.isalpha() or fold(lemma) == fold(t.text):
            continue  # the citation form *is* the answer: nothing to produce
        if dsp.in_compound(list(doc), t.i):
            continue  # "(lemma)que": the cue would stand inside a written word
        if salience(t, vocab_data=vocab_data, allow_propn=False) <= 0:
            continue
        features = _production_target(t, f)
        if features is None:
            continue
        targets[t.i] = features
        candidates.append(t)
    if not candidates:
        return None
    t = _weighted(candidates, doc, key=lambda c: c.i, vocab_data=vocab_data)
    features = targets[t.i]
    finite = t.pos_ in ("VERB", "AUX")
    accepted: list[str] = []
    analyses: dict[str, list[dict[str, str]]] = {}
    for form, feats in lx.paradigm(t.lemma_, t.pos_, attested=t.text):
        if finite and feats.get("VerbForm") != "Fin":
            continue   # a finite target is diagnosed against finite forms; the participles are most of a verb
        spelled = _spell(form, t.text, orth)
        analyses.setdefault(spelled, []).append(feats)
    # The cell's spellings: variants count (deum beside deorum), another
    # cell's form does not (amare, the infinitive, for amaris).
    for form in lx.cell_spellings(t.lemma_, t.pos_, features, attested=t.text):
        spelled = _spell(form, t.text, orth)
        if fold(spelled) not in {fold(a) for a in accepted}:
            accepted.append(spelled)
    exercise = FormProductionExercise(nlp=nlp)
    exercise.prepare(
        tokens=dsp.words(doc), target_idx=t.i, lemma=orth.show(str(t.lemma_)),
        features=features, accepted=accepted, analyses=analyses,
    )
    exercise.glue = tuple(dsp.glue_indices(doc))
    return exercise


# -- transform -----------------------------------------------------------------


def _compound_auxiliary(t: Any) -> bool:
    """*est* in *congressus est*: its tense is not the tense of the verb form
    it builds, so "present -> future" on it would be a false label."""
    if syn.base_dep(t) == "aux":
        return True
    head = getattr(t, "head", None)
    return (syn.base_dep(t) == "cop" and head is not None and head is not t
            and _feats(head).get("VerbForm") in ("Part", "Gdv"))


def _plan_tense(doc: Any, orth: lx.Orthography) -> list[dict]:
    plans = []
    for t in doc:
        f = _feats(t)
        if t.pos_ not in syn.VERBAL_POS or f.get("Mood") != "Ind" or f.get("Tense") not in _TENSES:
            continue
        if f.get("VerbForm", "Fin") != "Fin" or "Person" not in f:
            continue
        if f["Tense"] == "Fut" and f.get("Aspect") == "Perf":
            continue  # not one of _TENSES, and the tag often hides a perfect subjunctive (egeris)
        if _compound_auxiliary(t) or not _tag_checks(t, f):
            continue
        targets = [x for x in _TENSES if x != f["Tense"]]
        random.shuffle(targets)
        for to in targets:
            answer = lx.reinflect(t.lemma_, t.pos_, f, attested=t.text, Tense=to)
            if not answer or fold(answer) == fold(t.text):
                continue  # no such cell, or the same spelling (uenit): nothing to change
            answer = _spell(answer, t.text, orth)
            others = [lx.reinflect(t.lemma_, t.pos_, f, attested=t.text, Tense=x) for x in _TENSES if x not in (to, f["Tense"])]
            opts = _options(answer, [dsp.surface(t)] + [_spell(o, t.text, orth) for o in others if o])
            if opts:
                plans.append({"kind": "tense", "token": t, "feature": "Tense",
                              "from": f["Tense"], "to": to, "answer": answer, "options": opts})
                break
    return plans


def _bare_nominal(t: Any) -> bool:
    """A noun nothing agrees with (so changing it changes one word only)."""
    case = _feats(t).get("Case")
    for c in syn.children(t):
        if syn.base_dep(c) in ("amod", "det", "acl", "nummod", "appos", "conj", "flat"):
            return False
        # "fluminis Rheni": a noun or name in the same case is in apposition,
        # whatever relation the parse gives it.
        if case and c.pos_ in ("NOUN", "PROPN") and _feats(c).get("Case") == case:
            return False
    return True


def _stray_agreement(t: Any, doc: Any) -> bool:
    """Another adjective, determiner, pronoun or participle has ``t``'s case
    and number and the parse does not tie it to a different noun it agrees
    with ("quem ad finem", "memorem ... ob iram"): it may well belong to
    ``t``, and changing ``t`` alone would leave it behind."""
    f = _feats(t)
    for x in doc:
        if x.i == t.i:
            continue
        xf = _feats(x)
        if x.pos_ in ("DET", "NUM") and "Case" not in xf:
            return True  # tot, quot, quattuor: no ending shows what they count ("tot labores")
        adjectival = (x.pos_ in ("ADJ", "DET") or xf.get("VerbForm") in ("Part", "Gdv")
                      or (x.pos_ == "PRON" and "Person" not in xf))
        if not adjectival or xf.get("Case") != f.get("Case") or xf.get("Number") != f.get("Number"):
            continue
        head = getattr(x, "head", None)
        hf = _feats(head) if head is not None else {}
        if (head is not None and head.i not in (t.i, x.i) and head.pos_ in ("NOUN", "PROPN")
                and hf.get("Case") == xf.get("Case") and hf.get("Number") == xf.get("Number")):
            continue
        return True
    return False


def _plan_number(doc: Any, orth: lx.Orthography) -> list[dict]:
    plans = []
    for t in doc:
        f = _feats(t)
        if t.pos_ != "NOUN" or "Case" not in f or f.get("Number") not in _NUMBERS:
            continue
        if syn.base_dep(t) not in ("obj", "obl", "iobj", "nmod") or not _bare_nominal(t):
            continue
        head = getattr(t, "head", None)
        if syn.base_dep(t) == "nmod" and head is not None and _feats(head).get("Case") == f["Case"]:
            continue  # same case as its head: apposition under another name
        if _stray_agreement(t, doc) or not _tag_checks(t, {"Case": f["Case"], "Number": f["Number"]}):
            continue
        if fold(t.lemma_) in _IRREGULAR_NOUNS or _no_plural(t.lemma_, t.text):
            continue
        to = "Plur" if f["Number"] == "Sing" else "Sing"
        answer = lx.reinflect(t.lemma_, t.pos_, f, attested=t.text, Number=to)
        if not answer or fold(answer) == fold(t.text):
            continue
        answer = _spell(answer, t.text, orth)
        wrong = [lx.reinflect(t.lemma_, t.pos_, f, attested=t.text, Number=to, Case=c) for c in _CASES if c != f["Case"]]
        random.shuffle(wrong)
        opts = _options(answer, [dsp.surface(t)] + [_spell(w, t.text, orth) for w in wrong if w])
        if opts:
            plans.append({"kind": "number", "token": t, "feature": "Number",
                          "from": f["Number"], "to": to, "answer": answer, "options": opts})
    return plans


# Singular endings for proper names Whitaker's lacks (Orbilius, Titus,
# Iulia): regular first / second declension only. Anything else — Greek
# names (Danae, Perseus' -eus forms), third declension — is not guessed.
_NAME_ENDINGS: dict[str, dict[str, str]] = {
    "us": {"Nom": "us", "Gen": "i", "Dat": "o", "Acc": "um", "Abl": "o"},
    "a": {"Nom": "a", "Gen": "ae", "Dat": "ae", "Acc": "am", "Abl": "a"},
    "um": {"Nom": "um", "Gen": "i", "Dat": "o", "Acc": "um", "Abl": "o"},
}


def _name_form(t: Any, case: str) -> str | None:
    lemma = str(t.lemma_)
    if t.pos_ != "PROPN" or _feats(t).get("Number", "Sing") != "Sing":
        return None
    for nom, table in _NAME_ENDINGS.items():
        if lemma.endswith(nom) and len(lemma) > len(nom) + 1 and not lemma.endswith("eus"):
            return lemma[: -len(nom)] + table[case] if case in table else None
    return None


def _recase(phrase: list[Any], case: str, orth: lx.Orthography) -> list[str] | None:
    out = []
    for t in phrase:
        form = lx.reinflect(t.lemma_, t.pos_, _feats(t), attested=t.text, Case=case) or _name_form(t, case)
        if not form:
            return None
        out.append(_spell(form, t.text, orth))
    return out


def _plan_voice(doc: Any, orth: lx.Orthography) -> list[dict]:
    """Active -> passive for a simple transitive main clause (Initium §XVII)."""
    plans = []
    tokens = list(doc)
    for v in tokens:
        f = _feats(v)
        if not syn.is_root(v) or v.pos_ != "VERB" or f.get("Voice", "Act") != "Act":
            continue
        if f.get("Mood") != "Ind" or f.get("Tense") not in ("Pres", "Imp", "Fut"):
            continue
        if not _tag_checks(v, f):
            continue  # a deponent tagged active has no active form to turn passive
        kids = syn.children(v)
        subj = next((c for c in kids if syn.dep(c) == "nsubj" and c.pos_ in ("NOUN", "PROPN")), None)
        obj = next((c for c in kids if syn.dep(c) == "obj" and c.pos_ in ("NOUN", "PROPN")), None)
        if subj is None or obj is None:
            continue
        x_phrase, y_phrase = syn.subtree(subj), syn.subtree(obj)
        if any(syn.base_dep(t) not in ("amod", "det") for t in x_phrase + y_phrase if t not in (subj, obj)):
            continue
        y_number = _feats(obj).get("Number", "Sing")
        verb_pass = lx.reinflect(v.lemma_, v.pos_, f, attested=v.text, Voice="Pass", Person="3", Number=y_number)
        y_nom = _recase(y_phrase, "Nom", orth)
        x_abl = _recase(x_phrase, "Abl", orth)
        if not (verb_pass and y_nom and x_abl):
            continue
        verb_pass = _spell(verb_pass, v.text, orth)
        person = animacy_basis(subj) in ("entity", "animate_lemma")
        if person:
            agent = ["ab" if fold(x_abl[0])[:1] in "aeiouh" else "a"] + x_abl
        else:
            agent = list(x_abl)  # a thing: ablative of means, no preposition
        x_set, y_set = {t.i for t in x_phrase}, {t.i for t in y_phrase}

        def build(agent_words: list[str], patient_words: list[str], verb_word: str) -> str:
            words: list[str] = []
            glue: list[int] = []
            last = None
            for t in tokens:
                if t.i in x_set:
                    if t.i == min(x_set):
                        words.extend(agent_words)
                    last = None
                    continue
                if t.i in y_set:
                    if t.i == min(y_set):
                        words.extend(patient_words)
                    last = None
                    continue
                if last == t.i - 1 and dsp.is_glued(tokens, t.i):
                    glue.append(len(words))       # an enclitic stays on its word
                words.append(verb_word if t.i == v.i else dsp.surface(t))
                last = t.i
            if words:
                words[0] = words[0][:1].upper() + words[0][1:]
            return dsp.join_tokens(words, glue)

        answer = build(agent, y_nom, verb_pass)
        opts = _options(answer, [
            build(agent, dsp.words(y_phrase), verb_pass),   # patient left accusative
            build(agent, y_nom, dsp.surface(v)),            # verb left active
            build(dsp.words(x_phrase), y_nom, verb_pass),   # agent left nominative
        ])
        if opts:
            plans.append({"kind": "voice", "token": v, "feature": "Voice", "from": "Act", "to": "Pass",
                          "answer": answer, "options": opts})
    return plans


def make_transform_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    orthography: Any = None,
) -> TransformExercise | None:
    """One of: change a verb's tense, a noun's number, or the clause's voice."""
    if not lx.available():
        return None
    doc = nlp(sentence)
    orth = _orth(orthography, doc)
    kinds = [k for k in (_plan_tense(doc, orth), _plan_number(doc, orth), _plan_voice(doc, orth)) if k]
    if not kinds:
        return None
    plan = random.choice(random.choice(kinds))
    exercise = TransformExercise(nlp=nlp)
    exercise.glue = tuple(dsp.glue_indices(doc))
    exercise.prepare(
        tokens=dsp.words(doc),
        target_idx=None if plan["kind"] == "voice" else plan["token"].i,
        feature=plan["feature"], from_value=plan["from"], to_value=plan["to"],
        answer=plan["answer"], options=plan["options"],
        scope="sentence" if plan["kind"] == "voice" else "word",
        lemma=plan["token"].lemma_,
    )
    return exercise


# -- ending cloze --------------------------------------------------------------

# First/second-declension adjective endings by case / number / gender: the
# no-lexicon fallback for lemmas in -us.
_ENDINGS_12: tuple[tuple[str, str, str, frozenset[str]], ...] = (
    ("us", "Nom", "Sing", frozenset({"Masc"})), ("a", "Nom", "Sing", frozenset({"Fem"})),
    ("um", "Nom", "Sing", frozenset({"Neut"})), ("i", "Gen", "Sing", frozenset({"Masc", "Neut"})),
    ("ae", "Gen", "Sing", frozenset({"Fem"})), ("o", "Dat", "Sing", frozenset({"Masc", "Neut"})),
    ("ae", "Dat", "Sing", frozenset({"Fem"})), ("um", "Acc", "Sing", frozenset({"Masc", "Neut"})),
    ("am", "Acc", "Sing", frozenset({"Fem"})), ("o", "Abl", "Sing", frozenset({"Masc", "Neut"})),
    ("a", "Abl", "Sing", frozenset({"Fem"})), ("i", "Nom", "Plur", frozenset({"Masc"})),
    ("ae", "Nom", "Plur", frozenset({"Fem"})), ("a", "Nom", "Plur", frozenset({"Neut"})),
    ("orum", "Gen", "Plur", frozenset({"Masc", "Neut"})), ("arum", "Gen", "Plur", frozenset({"Fem"})),
    ("is", "Dat", "Plur", frozenset({"Masc", "Fem", "Neut"})), ("os", "Acc", "Plur", frozenset({"Masc"})),
    ("as", "Acc", "Plur", frozenset({"Fem"})), ("a", "Acc", "Plur", frozenset({"Neut"})),
    ("is", "Abl", "Plur", frozenset({"Masc", "Fem", "Neut"})),
)


# Longer sentences are not an agreement drill (the sweep had 61- and 99-token ones).
_MAX_ENDING_CLOZE_TOKENS = 40


def _agrees(case: str, number: str, genders: set[str] | frozenset[str], head: dict[str, str]) -> bool:
    if case != head.get("Case") or number != head.get("Number"):
        return False
    g = head.get("Gender")
    return not g or not genders or g in genders or "Com" in genders


def _ending_inventory(t: Any, orth: lx.Orthography) -> tuple[str, list[tuple[str, str, str, set[str]]]] | None:
    """``(stem, [(ending, case, number, genders)])`` for adjective token ``t``;
    the stem as the learner sees it."""
    word = dsp.surface(t)
    forms = [(orth.apply(f), feats) for f, feats in lx.paradigm(t.lemma_, "ADJ", attested=t.text)
             if feats.get("Degree", "Pos") == "Pos" and "Case" in feats]
    if forms:
        # The stem is what the oblique forms share (rubr-, ingent-), not what
        # the dictionary form shares with them (rub-er, ingen-s).
        def citation_shaped(feats: dict[str, str]) -> bool:
            return feats.get("Number") == "Sing" and (
                feats["Case"] in ("Nom", "Voc") or (feats["Case"] == "Acc" and feats.get("Gender") == "Neut"))

        low = [f.lower() for f, feats in forms if not citation_shaped(feats)]
        if not low:
            return None
        stem = low[0]
        for f in low[1:]:
            while not f.startswith(stem):
                stem = stem[:-1]
        if len(stem) < 2 or not fold(word).startswith(fold(stem)):
            return None
        inv = []
        for f, feats in forms:
            if not f.lower().startswith(stem):
                continue  # ruber, ingens: no ending on this stem
            g = feats.get("Gender")
            inv.append((f.lower()[len(stem):], feats["Case"], feats.get("Number", ""), {g} if g else set()))
        return word[: len(stem)], inv
    lemma = str(t.lemma_).lower()
    if lemma.endswith("us") and len(lemma) > 3 and fold(word).startswith(fold(lemma[:-2])):
        stem = lemma[:-2]
        return word[: len(stem)], [(e, c, n, set(g)) for e, c, n, g in _ENDINGS_12]
    return None


def make_ending_cloze_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    orthography: Any = None,
) -> EndingClozeExercise | None:
    """Blank the ending of an attributive adjective; distractors don't agree."""
    doc = nlp(sentence)
    if len(doc) > _MAX_ENDING_CLOZE_TOKENS:
        return None  # one adjective and its noun are lost in a period
    orth = _orth(orthography, doc)
    seen = [fold(x.text) for x in doc]
    candidates = []
    for t in doc:
        if getattr(t, "pos_", "") != "ADJ" or syn.base_dep(t) != "amod":
            continue
        if seen.count(fold(t.text)) > 1:
            continue  # the same form stands elsewhere in the sentence: the answer is on the page
        if dsp.in_compound(list(doc), t.i):
            continue  # "Alban___que": the gap would fall inside a written word
        head = t.head
        hf, af = _feats(head), _feats(t)
        if head is t or head.pos_ not in syn.NOMINAL_POS or "Case" not in hf or "Number" not in hf:
            continue
        if af.get("Case") != hf.get("Case") or af.get("Number") != hf.get("Number"):
            continue  # the parse disagrees with itself: not a safe agreement drill
        inv = _ending_inventory(t, orth)
        if inv is None:
            continue
        stem, endings = inv
        ending = dsp.surface(t)[len(stem):]
        if not ending:
            continue
        # An ending is right if any of its readings agrees with the noun
        # (-a: Nom. Sing. Fem. but also Abl. Sing. Fem.), wrong only if none does.
        fits = {fold(e) for e, c, n, g in endings if _agrees(c, n, g, hf)}
        if fold(ending) not in fits:
            # Not a positive ending that agrees: a comparative or superlative
            # (the model tags no Degree; -iore, -issimo are not endings), or tags that disagree.
            continue
        bad = sorted({e for e, c, n, g in endings if e and fold(e) not in fits})
        if len(bad) < 2:
            continue
        agreement = {k: hf[k] for k in ("Case", "Number", "Gender") if k in hf}
        candidates.append((t, head, stem, ending, bad, agreement))
    if not candidates:
        return None
    t, head, stem, ending, bad, agreement = random.choice(candidates)
    random.shuffle(bad)
    options = [ending] + bad[:3]
    random.shuffle(options)
    exercise = EndingClozeExercise(nlp=nlp)
    exercise.prepare(
        tokens=dsp.words(doc), target_idx=t.i, head_idx=head.i,
        stem=stem, ending=ending, options=options, agreement=agreement,
    )
    exercise.glue = tuple(dsp.glue_indices(doc))
    return exercise


# -- principal parts -----------------------------------------------------------

# Wrong formations per verb slot: another conjugation's pattern on the same
# stem — the mistake learners make (timavi for timui).
_VERB_SLOT_FAKES: dict[int, tuple[str, ...]] = {
    1: ("are", "ere", "ire"),
    2: ("avi", "evi", "ui", "ivi", "si"),
    3: ("atum", "itum", "tum", "sum", "etum"),
}

_VOWELS = frozenset("aeiouy")
# Consonants Latin lets stand before -t- (doctum, captum, partum) and -s- (mansi, cursum).
_BEFORE = {"t": frozenset("clnprs"), "s": frozenset("lnpr")}


def _fake_form(stem: str, suffix: str) -> str | None:
    """``stem + suffix`` as a wrong formation a learner could believe, or
    None where the join is not Latin (narr-sum, disced-tum, appell-tum)."""
    if not stem or not suffix:
        return None
    last, first = stem[-1].lower(), suffix[0]
    if first in _VOWELS:
        return None if last == first else stem + suffix          # no "statuui"
    if last == "u" and stem[-2:-1].lower() in _VOWELS | {"q"}:
        return None                                              # consonantal u (mou-, relinqu-): no "moutum"
    if last in _VOWELS:
        return stem + suffix
    if last not in _BEFORE.get(first, ()) or (len(stem) > 1 and stem[-2].lower() not in _VOWELS):
        return None                                              # one consonant, and one that can stand there
    return stem + suffix


def make_principal_parts_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    orthography: Any = None,
    *,
    nouns: bool = False,
) -> PrincipalPartsExercise | None:
    """Blank one principal part of a verb from the sentence; with ``nouns``, of a noun too
    (``principal_parts_extended``)."""
    if not lx.available():
        return None
    doc = nlp(sentence)
    orth = _orth(orthography, doc)
    plans = []
    for t in doc:
        if t.pos_ not in (("VERB", "NOUN") if nouns else ("VERB",)) or salience(t, vocab_data=vocab_data, allow_propn=False) <= 0:
            continue
        pp = lx.principal_parts(t.lemma_, t.pos_, attested=t.text)
        if not pp:
            continue
        parts = [orth.apply(p.strip()) for p in pp.split(",") if p.strip()]
        if parts[-1] == "c.":
            parts = parts[:-1]  # common gender: not a slot to show beside m. / f. / n.
        if t.pos_ == "VERB" and len(parts) >= 3:
            inf = parts[1]
            stem = next((inf[:-3] for suf in ("are", "ere", "ire") if inf.endswith(suf)), None)
            if not stem:
                continue  # irregular infinitive (esse, ferre, velle): no honest fakes
            for slot in range(1, len(parts)):
                fakes = [orth.apply(fake) for e in _VERB_SLOT_FAKES.get(slot, ())
                         if (fake := _fake_form(stem, e))]
                opts = _options(parts[slot], fakes)
                if opts:
                    plans.append((t, parts, slot, opts))
        elif t.pos_ == "NOUN" and len(parts) >= 2:
            others = [orth.apply(f) for f, feats in lx.paradigm(t.lemma_, "NOUN", attested=t.text)
                      if not (feats.get("Case") == "Gen" and feats.get("Number") == "Sing")
                      and not (feats.get("Number") == "Plur" and _no_plural(t.lemma_, t.text))]
            if fold(t.lemma_) in _IRREGULAR_NOUNS:
                others = []  # their generated forms are not all words (uem, ues)
            random.shuffle(others)
            opts = _options(parts[1], others)
            if opts:
                plans.append((t, parts, 1, opts))
            if len(parts) >= 3 and parts[2] in ("m.", "f.", "n."):
                plans.append((t, parts, 2, ["m.", "f.", "n."]))
    if not plans:
        return None
    t, parts, slot, opts = random.choice(plans)
    exercise = (PrincipalPartsExtendedExercise if nouns else PrincipalPartsExercise)(nlp=nlp)
    exercise.prepare(parts=parts, slot=slot, options=opts,
                     tokens=dsp.words(doc), target_idx=t.i, lemma=t.lemma_)
    exercise.glue = tuple(dsp.glue_indices(doc))
    return exercise


def make_principal_parts_extended_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    orthography: Any = None,
) -> PrincipalPartsExercise | None:
    """Blank one part of a verb's or a noun's dictionary entry from the sentence."""
    return make_principal_parts_exercise(nlp, sentence, vocab_data, orthography, nouns=True)


# -- paradigm sort (passage-level) ---------------------------------------------


def _direct_object(c: Any) -> bool:
    """An ``obj`` that looks like one: an accusative noun or pronoun with no
    preposition on it or on a word agreeing with it ("ad effeminandos
    animos"). Evidence that its verb has a passive (see make_synopsis_exercise)."""
    f = _feats(c)
    if syn.base_dep(c) != "obj" or c.pos_ not in syn.NOMINAL_POS or f.get("Case") != "Acc":
        return False
    return not any(syn.has_case_marker(x) for x in [c] + [k for k in syn.children(c) if _feats(k).get("Case") == "Acc"])


def passage_tokens(nlp: Any, text: str | list[str]) -> list[dict[str, Any]]:
    """Content tokens of the passage as plain dicts (text, lemma, pos, feats);
    ``text`` as the learner sees it. ``text`` may be the list of sentence
    strings to read (the ones that passed the sentence gate)."""
    out = []
    for doc in ([nlp(text)] if isinstance(text, str) else [nlp(s) for s in text]):
        for t in doc:
            if getattr(t, "pos_", "") in ("NOUN", "VERB", "ADJ") and str(t.text).isalpha():
                tok = {"text": dsp.surface(t), "lemma": t.lemma_, "pos": t.pos_, "feats": _feats(t)}
                if t.pos_ == "VERB" and any(_direct_object(c) for c in syn.children(t)):
                    tok["has_obj"] = True
                out.append(tok)
    return out


def _cell_forms(paradigm: list[tuple[str, dict[str, str]]], want: dict[str, str]) -> list[str]:
    out: list[str] = []
    for form, feats in paradigm:
        if lx.matches(feats, want) and form not in out:
            out.append(form)
    return out


def _noun_grid(lemma: str, attested_forms: list[dict], orth: lx.Orthography) -> dict | None:
    if fold(lemma) in _IRREGULAR_NOUNS:
        return None
    first = attested_forms[0]["text"]
    model = first
    if not lemma[:1].isupper():
        model = model.lower()  # a sentence-initial capital is not the noun's
    standard = lx.paradigm(lemma, "NOUN", attested=first)
    every = lx.paradigm(lemma, "NOUN", attested=first, include_alternates=True)
    numbers = ("Sing",) if _no_plural(lemma, first) else _NUMBERS
    cells: dict[str, str] = {}
    accepted: dict[str, list[str]] = {}
    variants: dict[str, list[str]] = {}
    for case in _CASES:
        for number in numbers:
            want = {"Case": case, "Number": number}
            forms = _cell_forms(standard, want)
            if not forms:
                continue
            key = f"{case}|{number}"
            variants[key] = _cell_forms(every, want)
            if key == "Gen|Sing":
                # -ius / -ium nouns: "fili" and "filii" are both the genitive
                # whichever the lexicon flags; a grammar prints -ii.
                twins = [v for v in variants[key]
                         if any((v.endswith("ii") and v[:-1] == f) or (f.endswith("ii") and f[:-1] == v) for f in forms)]
                forms = sorted(dict.fromkeys(forms + twins), key=lambda f: not f.endswith("ii"))
            cells[key] = _spell(forms[0], model, orth)
            accepted[key] = [_spell(f, model, orth) for f in forms[1:]]
    # What the passage attests must be what the chart shows: a form the
    # lexicon does not generate for that cell means a wrong tag or an
    # irregular noun (no chart); another spelling of the cell (consili) is shown as attested.
    for a in attested_forms:
        key = f"{a['feats'].get('Case')}|{a['feats'].get('Number')}"
        if key not in cells:
            continue
        hit = next((v for v in variants[key] if fold(v) == fold(a["text"])), None)
        if hit is None:
            return None
        shown = _spell(hit, model, orth)
        if fold(shown) != fold(cells[key]):
            accepted[key] = [cells[key]] + [x for x in accepted[key] if fold(x) != fold(shown)]
            cells[key] = shown
    # The vocative earns its row only where it differs from the nominative.
    if all(cells.get(f"Voc|{n}") == cells.get(f"Nom|{n}") for n in _NUMBERS):
        cells = {k: v for k, v in cells.items() if not k.startswith("Voc|")}
    if len(cells) < 5:
        return None
    attested = sorted({f"{a['feats'].get('Case')}|{a['feats'].get('Number')}" for a in attested_forms} & set(cells))
    rows = [c for c in _CASES if any(k.startswith(c + "|") for k in cells)]
    cols = [n for n in _NUMBERS if any(k.endswith("|" + n) for k in cells)]
    return {"lemma": orth.show(lemma), "row_feature": "Case", "rows": rows, "col_feature": "Number",
            "cols": cols, "cells": cells, "attested": attested, "fixed": {}, "source": "full",
            "accepted": {k: v for k, v in accepted.items() if k in cells and v}}


def _attested_cell(lemma: str, tok: dict, target: dict[str, str], shown: str, orth: lx.Orthography) -> str | None:
    """The spelling to show in the cell the passage token fills: the token's
    own when the lexicon generates it there (tenuere for tenuerunt), None
    when it does not (a wrong tag or lemma: no chart)."""
    if fold(shown) == fold(tok["text"]):
        return shown
    forms = lx.inflect(lemma, "VERB", target, attested=tok["text"], include_alternates=True)
    hit = next((f for f in forms if fold(f) == fold(tok["text"])), None)
    return _spell(hit, tok["text"].lower(), orth) if hit else None


def _verb_grid(tok: dict, orth: lx.Orthography) -> dict | None:
    f = tok["feats"]
    if f.get("Mood") != "Ind" or "Tense" not in f:
        return None
    fixed = {k: f[k] for k in ("Tense", "Mood", "Voice") if k in f}
    if f.get("Tense") == "Fut" and f.get("Aspect") == "Perf":
        fixed["Aspect"] = "Perf"   # the future perfect, not the future
    cells = {}
    for person in ("1", "2", "3"):
        for number in _NUMBERS:
            forms = lx.inflect(tok["lemma"], "VERB", {**fixed, "Person": person, "Number": number},
                               attested=tok["text"])
            if forms:
                cells[f"{person}|{number}"] = _spell(forms[0], tok["text"].lower(), orth)
    if len(cells) < 6:
        return None
    here = f"{f.get('Person')}|{f.get('Number')}"
    if here not in cells:
        return None
    shown = _attested_cell(tok["lemma"], tok, {**fixed, "Person": f["Person"], "Number": f["Number"]}, cells[here], orth)
    if shown is None:
        return None
    cells[here] = shown
    return {"lemma": orth.show(tok["lemma"]), "row_feature": "Person", "rows": ["1", "2", "3"], "col_feature": "Number",
            "cols": list(_NUMBERS), "cells": cells, "attested": [here], "fixed": fixed, "source": "full"}


def _attested_grid(lemma: str, forms: list[dict]) -> dict | None:
    cells: dict[str, str] = {}
    for a in forms:
        f = a["feats"]
        if "Case" in f and "Number" in f:
            cells.setdefault(f"{f['Case']}|{f['Number']}", a["text"])
    if len(cells) < 3:
        return None
    rows = [c for c in _CASES if any(k.startswith(c + "|") for k in cells)]
    cols = [n for n in _NUMBERS if any(k.endswith("|" + n) for k in cells)]
    return {"lemma": lemma, "row_feature": "Case", "rows": rows, "col_feature": "Number",
            "cols": cols, "cells": cells, "attested": sorted(cells), "fixed": {}, "source": "attested"}


def make_paradigm_sort_exercise(
    vocab_data: Any = None,
    nlp: Any = None,
    lexicon: Any = None,
    glosses: Any = None,
    passage_tokens: list[dict] | None = None,
    orthography: Any = None,
) -> ParadigmSortExercise | None:
    """A declension (or conjugation) chart for a lemma the passage uses.

    With latincy-lexicon: the full chart (nouns: case x number; verbs: person
    x number in the attested tense). Without: only the cells the passage
    attests, and only when it attests at least three of one lemma.
    """
    toks = passage_tokens or []
    if not toks:
        return None
    orth = orthography if orthography is not None else lx.Orthography(" ".join(t["text"] for t in toks))
    by_lemma: dict[str, list[dict]] = {}
    for t in toks:
        if t["pos"] == "NOUN" and "Case" in t["feats"]:
            by_lemma.setdefault(t["lemma"], []).append(t)
    grids: list[dict] = []
    if lx.available():
        grids += [g for lemma, forms in by_lemma.items() if (g := _noun_grid(lemma, forms, orth))]
        grids += [g for t in toks if t["pos"] == "VERB" and (g := _verb_grid(t, orth))]
    else:
        grids += [g for lemma, forms in by_lemma.items() if (g := _attested_grid(lemma, forms))]
    if not grids:
        return None
    exercise = ParadigmSortExercise(nlp=nlp)
    exercise.prepare(**random.choice(grids))
    return exercise



# -- typed grids: decline_typed, synopsis (passage-level) ------------------------

# Synopsis rows: the six indicative tenses; FutPerf is Tense=Fut + Aspect=Perf.
_SYNOPSIS_TENSES: dict[str, dict[str, str]] = {
    "Pres": {"Tense": "Pres"}, "Imp": {"Tense": "Imp"}, "Fut": {"Tense": "Fut"},
    "Past": {"Tense": "Past"}, "Pqp": {"Tense": "Pqp"}, "FutPerf": {"Tense": "Fut", "Aspect": "Perf"},
}


def make_decline_typed_exercise(
    vocab_data: Any = None,
    nlp: Any = None,
    lexicon: Any = None,
    glosses: Any = None,
    passage_tokens: list[dict] | None = None,
    orthography: Any = None,
) -> DeclineTypedExercise | None:
    """A noun's full declension to write, attested cells given as anchors."""
    if not lx.available():
        return None
    toks = passage_tokens or []
    orth = orthography if orthography is not None else lx.Orthography(" ".join(t["text"] for t in toks))
    by_lemma: dict[str, list[dict]] = {}
    for t in toks:
        if t["pos"] == "NOUN" and "Case" in t["feats"]:
            by_lemma.setdefault(t["lemma"], []).append(t)
    grids = [g for lemma, forms in by_lemma.items() if (g := _noun_grid(lemma, forms, orth))]
    grids = [g for g in grids if len(g["cells"]) - len(g["attested"]) >= 3]
    if not grids:
        return None
    exercise = DeclineTypedExercise(nlp=nlp)
    exercise.prepare(**random.choice(grids))
    return exercise


def make_synopsis_exercise(
    vocab_data: Any = None,
    nlp: Any = None,
    lexicon: Any = None,
    glosses: Any = None,
    passage_tokens: list[dict] | None = None,
    orthography: Any = None,
) -> SynopsisExercise | None:
    """A verb's synopsis in the person and number the passage uses it in:
    six indicative tenses x active / passive. Cells the generator cannot
    fill (the periphrastic perfect passive, a deponent's active) are left
    out of the grid rather than invented."""
    if not lx.available():
        return None
    toks = passage_tokens or []
    orth = orthography if orthography is not None else lx.Orthography(" ".join(t["text"] for t in toks))
    # A passive column needs evidence that the verb has a personal passive
    # (errantur, exciduntur are not forms to drill): Whitaker's marks it
    # transitive or deponent, or the passage uses it passively or with an object.
    passive_seen = {t["lemma"] for t in toks
                    if t["pos"] == "VERB" and (t.get("has_obj") or (t["feats"].get("Voice") == "Pass"
                                                                  and t["feats"].get("VerbForm", "Fin") == "Fin"))}
    grids = []
    for t in toks:
        f = t["feats"]
        if t["pos"] != "VERB" or f.get("Mood") != "Ind" or "Person" not in f or "Number" not in f:
            continue
        fixed = {"Person": f["Person"], "Number": f["Number"], "Mood": "Ind"}
        kind = lx.entry_info(t["lemma"], "VERB", t["text"]).get("verb_kind")
        voices = ("Act", "Pass") if kind in ("TRANS", "DEP") or t["lemma"] in passive_seen else ("Act",)
        cells: dict[str, str] = {}
        accepted: dict[str, list[str]] = {}
        for row, tense in _SYNOPSIS_TENSES.items():
            for voice in voices:
                forms = lx.inflect(t["lemma"], "VERB", {**fixed, **tense, "Voice": voice}, attested=t["text"])
                if forms:
                    key = f"{row}|{voice}"
                    cells[key] = _spell(forms[0], t["text"].lower(), orth)
                    accepted[key] = [_spell(x, t["text"].lower(), orth) for x in forms[1:]]
        if len(cells) < 6:
            continue
        here_tense = "FutPerf" if f.get("Tense") == "Fut" and f.get("Aspect") == "Perf" else f.get("Tense", "")
        here = f"{here_tense}|{f.get('Voice', 'Act')}"
        if here not in cells:
            continue
        shown = _attested_cell(t["lemma"], t, {**fixed, **_SYNOPSIS_TENSES[here_tense], "Voice": here.split("|")[1]},
                               cells[here], orth)
        if shown is None:
            continue
        if fold(shown) != fold(cells[here]):
            accepted[here] = [cells[here]] + [x for x in accepted[here] if fold(x) != fold(shown)]
            cells[here] = shown
        rows = [r for r in _SYNOPSIS_TENSES if any(k.startswith(r + "|") for k in cells)]
        cols = [v for v in ("Act", "Pass") if any(k.endswith("|" + v) for k in cells)]
        grids.append({"lemma": orth.show(t["lemma"]), "row_feature": "Tense", "rows": rows, "col_feature": "Voice",
                      "cols": cols, "cells": cells, "attested": [here], "fixed": fixed, "source": "full",
                      "accepted": {k: v for k, v in accepted.items() if v}})
    if not grids:
        return None
    exercise = SynopsisExercise(nlp=nlp)
    exercise.prepare(**random.choice(grids))
    return exercise
