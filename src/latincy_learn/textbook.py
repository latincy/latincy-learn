"""Factories for the exercise types modeled on the textbook tradition.

Each factory projects one exercise from a parsed sentence (or passage), in
the same shape as the factories in ``generation.py`` — ``(nlp, sentence,
vocab_data, **passage_pools) -> Exercise | None`` — and is registered there.
Sources for each type are cited in the exercise modules; the survey that
motivated them is ``.claude/reports/2026-10-28-textbook-exercise-types.md``.
"""
from __future__ import annotations

import random
from typing import Any

from latincy_learn import display as dsp
from latincy_learn import syntax as syn
from latincy_learn.exercises.case_function import CaseFunctionExercise, classify
from latincy_learn.exercises.wh_question import (
    QUESTION_RELATIONS,
    WhQuestionExercise,
    animacy_basis,
    interrogative,
)
from latincy_learn.exercises.recall import RecallExercise, words_of
from latincy_learn.exercises.relative_pronoun import QUI, RelativePronounExercise, qui_form
from latincy_learn.exercises.sentence_tiles import SentenceTilesExercise
from latincy_learn.exercises.word_order import WordOrderExercise
from latincy_learn.generation import _is_name, _sentence_initial, _token_gloss, has_finite_root, salience


def _weighted(candidates: list[Any], doc: Any, key, vocab_data: Any = None) -> Any:
    weights = [
        max(salience(doc[key(c)], vocab_data=vocab_data, allow_propn=True), 0.05)
        for c in candidates
    ]
    return random.choices(candidates, weights=weights, k=1)[0]


# -- wh_question ---------------------------------------------------------------


def _initial_common(token: Any) -> bool:
    """A sentence-initial capital on a word that is no name: not a PROPN, or
    a "PROPN" the lexicon glosses as a common word (*Tranquillum*: "calm
    weather"; a name's gloss is capitalized)."""
    if getattr(token, "pos_", "") != "PROPN":
        return True
    return _token_gloss(token)[:1].islower()


def _question_text(tokens: list[Any], removed: set[int], wh: str) -> str | None:
    """Front ``wh`` and keep the rest of the clause, punctuation tidied,
    spaced as the passage spaces it."""
    kept = [t for t in tokens if t.i not in removed]
    while kept and syn.is_punct(kept[-1]):
        kept.pop()
    words: list[Any] = []
    for t in kept:
        if syn.is_punct(t) and (not words or str(words[-1].text) in (",", ";", ":")):
            continue  # collapse ", ," left where the answer was cut out
        words.append(t)
    while words and str(words[0].text) in (",", ";", ":"):
        words.pop(0)
    while words and str(words[-1].text) in (",", ";", ":"):
        words.pop()
    if not any(any(c.isalnum() for c in str(t.text)) for t in words):
        return None
    first = words[0]
    replace: dict[int, str] = {}
    if _sentence_initial(tokens, first.i) and _initial_common(first):
        replace[first.i] = dsp.lower_first(dsp.surface(first))
    return f"{wh[:1].upper()}{wh[1:]} {dsp.sentence_text(words, replace)}?"


def _coordinated(token: Any, verb: Any, rel: str) -> bool:
    """A conjoined nominal ("Puellae et pueri"), or one of several subjects of
    the verb (the parse some models give the same phrase). Two objects are not
    coordination: "pueros grammaticam docet"."""
    if any(syn.base_dep(c) == "conj" for c in syn.children(token)):
        return True
    return rel == "nsubj" and sum(1 for c in syn.children(verb) if syn.base_dep(c) == "nsubj") > 1


def _has_wh_already(tokens: list[Any]) -> bool:
    """The sentence is a question, or a relative / interrogative opens it,
    alone or after its preposition ("Quam Iuno fertur …", "Qua de causa …",
    "ad quem …"): no second interrogative fits in front."""
    words = [t for t in tokens if not syn.is_punct(t)]
    if words and getattr(words[0], "pos_", "") == "ADP":
        words = words[1:]
    return any(t.text == "?" for t in tokens) or (bool(words) and syn.is_wh(words[0]))


def make_wh_question_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> WhQuestionExercise | None:
    """A Latin wh-question on the main clause, answered from the sentence.

    Candidates: a nominal ``nsubj`` / ``obj`` / ``iobj`` of the root verb in
    the case that relation expects, whose subtree is contiguous. The subtree
    is the answer (any word in it counts when clicked); the question fronts
    the interrogative and keeps the rest of the clause, without its adverbial
    clauses. A coordinated nominal is skipped: the interrogative's gender and
    number would be the group's ("Mater et pater … amant" -> "Qui", not
    "Quis"), not the head noun's. So is a sentence whose main verb is not
    indicative, and an arc the morphology does not bear out
    (``syntax.plausible``).
    """
    doc = nlp(sentence)
    tokens = list(doc)
    if syn.has_orphan(tokens) or _has_wh_already(tokens) or not has_finite_root(doc):
        return None
    roots = [t for t in tokens if syn.is_root(t) and getattr(t, "pos_", "") in syn.VERBAL_POS
             and syn.mood(t) == "Ind"]
    candidates: list[tuple[Any, str, Any]] = []
    for verb in roots:
        for child in syn.children(verb):
            rel = syn.base_dep(child)
            want_case = QUESTION_RELATIONS.get(rel)
            if not want_case or getattr(child, "pos_", "") not in syn.NOMINAL_POS:
                continue
            f = syn.feats(child)
            if f.get("Case") != want_case or syn.is_wh(child):
                continue
            if not syn.plausible(rel, child, verb):
                continue
            if animacy_basis(child) is None:
                continue  # quis vs quid unknowable — skip rather than guess
            phrase = syn.subtree(child)
            if not syn.contiguous(t.i for t in phrase):
                continue
            # "maria omnia circum": a phrase with a preposition in it is not
            # an argument of the verb, whatever the arc says.
            if any(getattr(t, "pos_", "") == "ADP" for t in phrase):
                continue
            if _coordinated(child, verb, rel):
                continue
            candidates.append((child, rel, verb))
    if not candidates:
        return None
    head, rel, verb = _weighted(candidates, doc, key=lambda c: c[0].i)
    f = syn.feats(head)
    wh = interrogative(f.get("Case", ""), f.get("Number", ""), f.get("Gender", ""), rel)
    if wh is None:
        return None
    full = {t.i for t in syn.subtree(head)}
    span = sorted(i for i in full if not syn.is_punct(doc[i]))
    # The question is the main clause: "…, quod fere cotidianis proeliis
    # contendunt" is not part of what is asked.
    aside = {t.i for c in syn.children(verb) if syn.base_dep(c) == "advcl" for t in syn.subtree(c)}
    question = _question_text(tokens, full | aside, wh)
    if question is None:
        return None
    basis = animacy_basis(head) or ""
    exercise = WhQuestionExercise(nlp=nlp)
    exercise.prepare(
        tokens=dsp.words(tokens), question=question,
        answer_indices=span, answer_head=head.i, relation=rel, basis=basis,
    )
    exercise.glue = tuple(dsp.glue_indices(tokens))
    return exercise


# -- case function -------------------------------------------------------------


def make_case_function_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> CaseFunctionExercise | None:
    """Highlight a nominal whose function the parse determines; ask for it."""
    doc = nlp(sentence)
    if syn.has_orphan(doc):
        return None
    candidates = []
    for t in doc:
        if getattr(t, "pos_", "") not in syn.NOMINAL_POS:
            continue
        if syn.is_wh(t):
            continue
        fn = classify(t)
        if fn:
            candidates.append((t, fn))
    if not candidates:
        return None
    # Prefer variety of functions over always picking the subject.
    by_fn: dict[str, list[tuple[Any, str]]] = {}
    for c in candidates:
        by_fn.setdefault(c[1], []).append(c)
    fn = random.choice(sorted(by_fn))
    token, _ = _weighted(by_fn[fn], doc, key=lambda c: c[0].i)
    exercise = CaseFunctionExercise(nlp=nlp)
    exercise.prepare(
        tokens=dsp.words(doc), target_idx=token.i,
        function=fn, case=syn.feats(token).get("Case", ""),
    )
    exercise.glue = tuple(dsp.glue_indices(doc))
    return exercise


# -- word order ----------------------------------------------------------------


# One clause's order can be taken in at a glance; a period's cannot.
_ORDER_WORDS = 25


def make_word_order_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> WordOrderExercise | None:
    """Find a marked word order (see ``exercises/word_order.py`` for the claim).

    Every word in the sentence that shows the chosen pattern is accepted.
    """
    doc = nlp(sentence)
    tokens = list(doc)
    if syn.has_orphan(tokens) or sum(1 for t in tokens if not syn.is_punct(t)) > _ORDER_WORDS:
        return None
    found: list[tuple[int, str]] = []
    for verb in tokens:
        if getattr(verb, "pos_", "") not in syn.VERBAL_POS:
            continue
        kids = syn.children(verb)
        subjects = [c for c in kids if syn.base_dep(c) == "nsubj"]
        if len(subjects) != 1 or not syn.plausible("nsubj", subjects[0], verb):
            continue
        subj = subjects[0]
        # Relative and interrogative pronouns precede their verb by rule, and
        # personal and reflexive pronouns stand early by habit ("sese", "id"),
        # not for emphasis: never "marked".
        for obj in kids:
            if (syn.base_dep(obj) == "obj" and getattr(obj, "pos_", "") != "PRON"
                    and syn.plausible("obj", obj, verb) and obj.i < subj.i):
                found.append((obj.i, "object_before_subject"))
        if (
            syn.is_root(verb) and subj.i > verb.i
            and all(syn.is_punct(t) for t in tokens[: verb.i])
        ):
            found.append((verb.i, "verb_initial"))
    if not found:
        return None
    idx, pattern = random.choice(found)
    exercise = WordOrderExercise(nlp=nlp)
    exercise.prepare(tokens=dsp.words(tokens), answer_idx=idx, pattern=pattern,
                     also=[i for i, p in found if p == pattern and i != idx])
    exercise.glue = tuple(dsp.glue_indices(tokens))
    return exercise


# -- recall --------------------------------------------------------------------

_RECALL_WORDS = (4, 14)   # long enough to need memory, short enough to hold


def make_recall_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> RecallExercise | None:
    """A sentence of moderate length to reproduce from memory: a whole
    clause (a finite main verb, where the parse says), each enclitic written
    onto its word ("virumque")."""
    doc = nlp(sentence)
    if not has_finite_root(doc):
        return None
    tokens = dsp.merged_words(doc)
    n = len(words_of(tokens))
    if not _RECALL_WORDS[0] <= n <= _RECALL_WORDS[1]:
        return None
    exercise = RecallExercise(nlp=nlp)
    exercise.prepare(tokens=tokens)
    return exercise


# Tiles: long enough to need remembering, short enough to fit as buttons.
_TILE_WORDS = (4, 10)


def make_sentence_tiles_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> SentenceTilesExercise | None:
    """A sentence to read, then rebuild from its shuffled words: a whole
    clause, each enclitic on its word, and no capital on the first tile
    unless it is a name (it would give the first tile away)."""
    doc = nlp(sentence)
    if not has_finite_root(doc):
        return None
    toks = list(doc)
    tokens = dsp.merged_words(toks)
    if not _TILE_WORDS[0] <= len(words_of(tokens)) <= _TILE_WORDS[1]:
        return None
    first = next((i for i, t in enumerate(toks) if any(c.isalnum() for c in str(t.text))), None)
    exercise = SentenceTilesExercise(nlp=nlp)
    try:
        exercise.prepare(tokens=tokens, lower_first=first is not None and not _is_name(toks, first))
    except ValueError:
        return None
    return exercise


# -- relative pronoun ------------------------------------------------------------


def make_relative_pronoun_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> RelativePronounExercise | None:
    """Blank a relative pronoun; options each break one agreement rule.

    The pronoun must head (or sit in) an ``acl:relcl`` clause whose head
    noun is the antecedent; its own Case / Number / Gender must spell the
    form it has (a parse that disagrees with itself is skipped), and the
    antecedent must agree with it (``syntax.relative_antecedent``).
    """
    doc = nlp(sentence)
    if syn.has_orphan(doc):
        return None
    candidates = []
    for t in doc:
        f = syn.feats(t)
        if not syn.is_relative(t) or str(t.lemma_).lower() not in ("qui", "quis"):
            continue
        clause = t.head
        if clause is None or clause is t or syn.dep(clause) != "acl:relcl":
            continue
        antecedent = syn.relative_antecedent(t, clause)
        if antecedent is None:
            continue
        want = {k: f.get(k, "") for k in ("Case", "Number", "Gender")}
        if qui_form(want["Case"], want["Number"], want["Gender"]) != t.text.lower():
            continue
        candidates.append((t, antecedent, want))
    if not candidates:
        return None
    t, antecedent, want = random.choice(candidates)
    answer = dsp.surface(t)
    # One distractor per rule — wrong gender, wrong number, wrong case — so
    # each wrong pick names the misapplied rule; skip forms spelling the answer.
    def pick(forms: list[str | None]) -> str | None:
        pool = [f for f in forms if f and f != answer.lower() and f not in keep]
        return random.choice(pool) if pool else None

    keep: list[str] = []
    other_number = "Plur" if want["Number"] == "Sing" else "Sing"
    for group in (
        [qui_form(want["Case"], want["Number"], g) for g in ("Masc", "Fem", "Neut") if g != want["Gender"]],
        [qui_form(want["Case"], other_number, want["Gender"])],
        [qui_form(c, want["Number"], want["Gender"]) for c in ("Nom", "Gen", "Dat", "Acc", "Abl") if c != want["Case"]],
    ):
        choice = pick(group)
        if choice:
            keep.append(choice)
    if len(keep) < 2:
        return None
    options = [answer] + keep
    random.shuffle(options)
    exercise = RelativePronounExercise(nlp=nlp)
    exercise.prepare(tokens=dsp.words(doc), target_idx=t.i, antecedent_idx=antecedent.i,
                     want=want, options=options)
    exercise.glue = tuple(dsp.glue_indices(doc))
    return exercise
