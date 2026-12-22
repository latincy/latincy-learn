"""Factories for the clause-rewrite types: relative_rewrite, participle_rewrite.

Both start from a real relative clause in the passage (``acl:relcl`` headed,
contiguous, indicative, after its antecedent) and rebuild the sentence
around it, so the passage's own Latin is always one side of the exercise.
Registered in ``generation.py`` like the other textbook factories.
"""
from __future__ import annotations

import random
from typing import Any, Iterator

from latincy_learn import display as dsp
from latincy_learn import syntax as syn
from latincy_learn.data import lexicon as lx
from latincy_learn.exercises.participle_rewrite import ParticipleRewriteExercise
from latincy_learn.exercises.relative_pronoun import qui_form
from latincy_learn.exercises.relative_rewrite import RelativeRewriteExercise, is_form
from latincy_learn.text import fold

_CASES = ("Nom", "Gen", "Dat", "Acc", "Abl")
_FINAL = {".", ";", "?", "!", ":"}


def _indicative(clause: Any) -> bool:
    """The clause's verb (or its auxiliary / copula) is indicative."""
    if syn.feats(clause).get("Mood") == "Ind":
        return True
    return any(syn.base_dep(c) in ("aux", "cop") and syn.feats(c).get("Mood") == "Ind"
               for c in syn.children(clause))


def relative_clauses(doc: Any) -> Iterator[tuple[Any, Any, Any, int, int, dict[str, str]]]:
    """``(pronoun, clause_head, antecedent, start, end, want)`` for each
    relative clause the rewrites can use: the pronoun is a form of *qui*
    whose own features spell it, the clause is contiguous (edge punctuation
    trimmed) and indicative, and the antecedent comes before it and agrees
    with the pronoun (``syntax.relative_antecedent``)."""
    if syn.has_orphan(doc):
        return
    for t in doc:
        if not syn.is_relative(t) or str(t.lemma_).lower() != "qui":
            continue
        clause = t.head
        if clause is None or clause is t or syn.dep(clause) != "acl:relcl":
            continue
        # The relative agrees with its antecedent in number and gender; a
        # parse that attaches it elsewhere fails this and is skipped.
        antecedent = syn.relative_antecedent(t, clause)
        if antecedent is None:
            continue
        f = syn.feats(t)
        want = {k: f.get(k, "") for k in ("Case", "Number", "Gender")}
        if qui_form(want["Case"], want["Number"], want["Gender"]) != fold(t.text):
            continue
        span = [x for x in syn.subtree(clause)]
        while span and syn.is_punct(span[0]):
            span.pop(0)
        while span and syn.is_punct(span[-1]):
            span.pop()
        idx = [x.i for x in span]
        if not idx or not syn.contiguous(idx) or t.i not in idx or antecedent.i >= idx[0]:
            continue
        # The pronoun opens its clause (after at most a preposition: "in quo");
        # anything else, or brackets inside, is a parse to distrust.
        lead = [x for x in span if x.i < t.i]
        if len(lead) > 1 or any(getattr(x, "pos_", "") != "ADP" for x in lead):
            continue
        if any(x.text in "()[]" for x in span):
            continue
        if not _indicative(clause):
            continue
        yield t, clause, antecedent, idx[0], idx[-1], want


# -- relative_rewrite ----------------------------------------------------------

_MAX_AFTER = 8


def _words_after(doc: Any, end: int) -> int:
    return sum(1 for t in doc if t.i > end and not syn.is_punct(t))


def _liftable(doc: Any, found: tuple[Any, Any, Any, int, int, dict[str, str]]) -> bool:
    """Can the clause follow the rest as "… et is …"?

    What is left must be a sentence (a finite verb: not "altera ex parte
    monte Iura altissimo et is …"). And the clause must already end the
    sentence, or hang on a word of the main clause: lifted from inside a
    subordinate clause to the end ("ut omittam Philippum, quem …, … rex
    Antiochus fuit"), "et is" would no longer continue the clause it came
    from.
    """
    _, clause, _, start, end, _ = found
    if not any(syn.finite_form(t) is t for t in doc if not start <= t.i <= end):
        return False
    return _words_after(doc, end) == 0 or syn.is_root(clause.head.head)


def make_relative_rewrite_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
) -> RelativeRewriteExercise | None:
    """Lift a relative clause out as "… et is …"; the passage's sentence is
    the answer."""
    from latincy_learn.generation import has_finite_root

    doc = nlp(sentence)
    if not has_finite_root(doc):
        return None
    # The textbook item resumes the noun in a clause that follows the whole
    # first clause; prefer relatives that already end the sentence, and keep
    # the rest short enough that "et is …" still points back unambiguously.
    found = [c for c in relative_clauses(doc)
             if _words_after(doc, c[4]) <= _MAX_AFTER and _liftable(doc, c)]
    if not found:
        return None
    final_ones = [c for c in found if _words_after(doc, c[4]) == 0]
    rel, _, antecedent, start, end, want = random.choice(final_ones or found)
    resumptive = is_form(want["Case"], want["Number"], want["Gender"])
    if resumptive is None:
        return None
    toks = dsp.words(doc)
    glued = set(dsp.glue_indices(doc))
    # Positions in the passage's sentence; None stands for the added "et".
    before, after = list(range(start)), list(range(end + 1, len(toks)))
    if before and toks[before[-1]] == ",":
        before = before[:-1]
        if after and toks[after[0]] == ",":
            after = after[1:]           # a parenthetical clause: both commas go
    main = before + after
    final = main.pop() if main and toks[main[-1]] in _FINAL else None
    while main and toks[main[-1]] == ",":
        main.pop()
    clause = list(range(start, end + 1))
    if len([i for i in main if any(c.isalnum() for c in toks[i])]) < 2 or len(clause) < 2:
        return None
    order: list[int | None] = [*main, None, *clause, *([final] if final is not None else [])]
    tokens = ["et" if i is None else (resumptive if i == rel.i else toks[i]) for i in order]
    exercise = RelativeRewriteExercise(nlp=nlp)
    exercise.prepare(
        tokens=tokens,
        target_idx=order.index(rel.i),
        antecedent_idx=order.index(antecedent.i) if antecedent.i in order else antecedent.i,
        answer_tokens=toks,
        pronoun=dsp.surface(rel),
        want=want,
        answer_glue=sorted(glued),
    )
    # An enclitic stays on its word where its word stays before it.
    exercise.glue = tuple(k for k, i in enumerate(order)
                          if k and i is not None and i in glued and order[k - 1] == i - 1)
    return exercise


# -- participle_rewrite --------------------------------------------------------


def _deponent(lemma: str, attested: str | None = None) -> bool:
    """*loquor*, *sortior*: Whitaker's entry of the verb (the one that
    generates ``attested``, the passage's form) is a deponent; else, with no
    entry to ask, a paradigm without active finite forms."""
    kind = lx.entry_info(lemma, "VERB", attested=attested).get("verb_kind")
    if kind:
        return kind == "DEP"
    return not lx.inflect(lemma, "VERB", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres",
                                          "Voice": "Act", "Person": "3", "Number": "Sing"},
                          attested=attested)


def _participle_plan(verb: Any) -> tuple[dict[str, str], dict[str, str]] | None:
    """``(participle tense/voice, the wrong-tense alternative)`` for a
    relative clause's verb, or None when no participle can replace it
    (a true passive imperfect: Latin has no present passive participle)."""
    f = lx.canonical(syn.feats(verb))
    present = {"Tense": "Pres", "Voice": "Act"}
    perfect = {"Tense": "Past", "Voice": "Pass"}
    future = {"Tense": "Fut", "Voice": "Act"}
    if f.get("VerbForm") == "Part" and f.get("Voice") == "Pass" and f.get("Tense") in (None, "Past"):
        return perfect, present          # "qui relicti erant" -> relicti
    if f.get("VerbForm") != "Fin" or f.get("Mood") != "Ind":
        return None
    if f.get("Tense") in ("Pres", "Imp"):
        if f.get("Voice") == "Act" or (f.get("Voice") == "Pass" and _deponent(verb.lemma_, str(verb.text))):
            return present, perfect      # "qui currit / currebat" -> currens
        return None
    if f.get("Tense") == "Fut" and f.get("Voice") == "Act":
        return future, present
    return None


def make_participle_rewrite_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    orthography: lx.Orthography | None = None,
) -> ParticipleRewriteExercise | None:
    """Replace a subject relative clause with the participle of its verb."""
    doc = nlp(sentence)
    found = [c for c in relative_clauses(doc) if syn.base_dep(c[0]) == "nsubj"]
    random.shuffle(found)
    for rel, verb, antecedent, start, end, want in found:
        case = syn.feats(antecedent).get("Case")
        if case == "Voc" and syn.base_dep(antecedent) == "nsubj":
            case = "Nom"                 # a subject can't be vocative: LatinCy's Nom/Voc slip
        if case not in _CASES or getattr(verb, "pos_", "") not in ("VERB", "AUX"):
            continue
        if any(syn.base_dep(c) == "conj" and getattr(c, "pos_", "") in ("VERB", "AUX")
               for c in syn.children(verb)):
            continue                     # "qui … uastabat et … terrebat": two verbs, one participle won't do
        plan = _participle_plan(verb)
        if plan is None:
            continue
        right, wrong_tense = plan
        agree = {"Case": case, "Number": want["Number"], "Gender": want["Gender"]}

        def form(tv: dict[str, str], **override: str) -> str | None:
            target = {"VerbForm": "Part", **tv, **agree, **override}
            forms = lx.inflect(verb.lemma_, "VERB", target, attested=verb.text)
            if not forms:
                return None
            # A present participle doing a verb's work has its ablative
            # singular in -e ("flumine … dividente"); -i is the adjective's.
            if (target["Tense"], target["Case"], target["Number"]) == ("Pres", "Abl", "Sing"):
                forms = sorted(forms, key=lambda f: not f.endswith("e"))
            return orthography.apply(forms[0]) if orthography else forms[0]

        answer = form(right)
        if not answer:
            continue
        options = {answer: {"Tense": right["Tense"], "Case": case, "Number": want["Number"]}}
        other_number = "Plur" if want["Number"] == "Sing" else "Sing"
        # The relative's own case is the classic slip; else any other case.
        wrong_case = want["Case"] if want["Case"] != case else ("Acc" if case != "Acc" else "Nom")
        for tv, override, feats in (
            (wrong_tense, {}, {"Tense": wrong_tense["Tense"], "Case": case, "Number": want["Number"]}),
            (right, {"Case": wrong_case}, {"Tense": right["Tense"], "Case": wrong_case, "Number": want["Number"]}),
            (right, {"Number": other_number}, {"Tense": right["Tense"], "Case": case, "Number": other_number}),
        ):
            alt = form(tv, **override)
            if alt and fold(alt) not in {fold(o) for o in options}:
                options[alt] = feats
        if len(options) < 3:
            continue
        # The sentence with the clause reduced: no pronoun, no auxiliary, the
        # verb's slot blank.
        drop = {rel.i} | {c.i for c in syn.children(verb) if syn.base_dep(c) in ("aux", "cop")}
        glued = set(dsp.glue_indices(doc))
        tokens: list[str] = []
        kept: list[int] = []
        target = 0
        for t in doc:
            if t.i in drop:
                continue
            if t.text == "," and tokens and tokens[-1] == ",":
                continue                 # "cancer ingens , qui , dum …": one comma is left
            if t.i == verb.i:
                target = len(tokens)
            tokens.append(dsp.surface(t))
            kept.append(t.i)
        tokens[target] = answer
        exercise = ParticipleRewriteExercise(nlp=nlp)
        exercise.prepare(
            source=dsp.words(doc), span=(start, end), tokens=tokens,
            target_idx=target, antecedent_idx=antecedent.i, answer=answer,
            want={"Tense": right["Tense"], "Case": case, "Number": want["Number"]},
            options=options, lemma=verb.lemma_,
        )
        exercise.source_glue = tuple(sorted(glued))
        exercise.glue = tuple(k for k, i in enumerate(kept)
                              if k and i in glued and kept[k - 1] == i - 1 and k - 1 != target)
        return exercise
    return None
