"""Small dependency-tree helpers shared by the syntax-family exercises.

Works on spaCy tokens and on substrate tokens alike (``.dep_``, ``.head``,
``.children``, ``.i``, ``.morph``): no spaCy import. Deprels are compared by
their base relation (``nsubj:pass`` counts as ``nsubj``), and the root is
recognized both as spaCy's ``ROOT`` and UD's ``root``.
"""
from __future__ import annotations

from typing import Any, Iterable

NOMINAL_POS = frozenset({"NOUN", "PROPN", "PRON"})
VERBAL_POS = frozenset({"VERB", "AUX"})


def dep(token: Any) -> str:
    """The full deprel, lower-cased (``"nsubj:pass"``, ``"root"``)."""
    return str(getattr(token, "dep_", "") or "").lower()


def base_dep(token: Any) -> str:
    """The deprel without its subtype (``"nsubj:pass"`` -> ``"nsubj"``)."""
    return dep(token).split(":", 1)[0]


def feats(token: Any) -> dict[str, str]:
    try:
        return dict(token.morph.to_dict())
    except Exception:
        return {}


def children(token: Any) -> list[Any]:
    try:
        return list(getattr(token, "children", []) or [])
    except TypeError:
        return []


def is_root(token: Any) -> bool:
    head = getattr(token, "head", None)
    return base_dep(token) == "root" or head is None or head is token or getattr(head, "i", -1) == token.i


def subtree(token: Any) -> list[Any]:
    """The token and all its descendants, in sentence order."""
    out: list[Any] = []
    stack = [token]
    seen: set[int] = set()
    while stack:
        t = stack.pop()
        if t.i in seen:
            continue
        seen.add(t.i)
        out.append(t)
        stack.extend(children(t))
    return sorted(out, key=lambda t: t.i)


def contiguous(indices: Iterable[int]) -> bool:
    idx = sorted(indices)
    return bool(idx) and idx == list(range(idx[0], idx[-1] + 1))


def is_punct(token: Any) -> bool:
    text = str(getattr(token, "text", ""))
    return getattr(token, "pos_", "") == "PUNCT" or (bool(text) and not any(c.isalnum() for c in text))


def has_case_marker(token: Any) -> bool:
    """Does a preposition govern this nominal (a ``case`` child that is an ADP)?"""
    return any(base_dep(c) == "case" and getattr(c, "pos_", "") == "ADP" for c in children(token))


def has_copula(token: Any) -> bool:
    return any(base_dep(c) == "cop" for c in children(token))


# Lemmas of the relative / interrogative pronouns. LatinCy does not emit
# ``PronType`` for them, so lemma + POS + clause attachment is the signal
# (``PronType`` is still honoured when a parser does supply it).
_WH_LEMMAS = frozenset({"qui", "quis", "quisnam", "uter", "quicumque", "quisquis"})


def is_relative(token: Any) -> bool:
    """A relative pronoun: ``PronType=Rel``, or a ``qui``-family pronoun /
    determiner inside a relative clause (its head is ``acl:relcl``)."""
    if feats(token).get("PronType") == "Rel":
        return True
    if str(getattr(token, "lemma_", "")).lower() not in _WH_LEMMAS:
        return False
    if getattr(token, "pos_", "") not in ("PRON", "DET"):
        return False
    head = getattr(token, "head", None)
    return head is not None and head is not token and dep(head) == "acl:relcl"


def is_wh(token: Any) -> bool:
    """A relative or interrogative pronoun / determiner (fronted by rule, so
    never 'marked' word order, and never itself the answer to a question)."""
    if feats(token).get("PronType") in ("Rel", "Int"):
        return True
    return (str(getattr(token, "lemma_", "")).lower() in _WH_LEMMAS
            and getattr(token, "pos_", "") in ("PRON", "DET"))


# -- distrusting a parse ---------------------------------------------------------
#
# The syntax drills key their answers on the parser's arcs, so a wrong arc is
# a wrong card. These checks cost nothing and catch the arcs a Latin parser
# most often gets wrong: an arc that fails one is skipped, not asked about.


def has_orphan(tokens: Iterable[Any]) -> bool:
    """An ``orphan`` arc marks ellipsis ("unam incolunt Belgae, aliam
    Aquitani"): the parse around a gapped verb is not one to ask about."""
    return any(base_dep(t) == "orphan" for t in tokens)


def _predicate_forms(head: Any) -> list[Any]:
    """A predicate's own form and its auxiliaries / copula."""
    return [head] + [c for c in children(head) if base_dep(c) in ("aux", "cop")]


def _is_finite(token: Any) -> bool:
    """``VerbForm=Fin``, or (annotation that leaves ``VerbForm`` off finite
    verbs) a mood with no ``VerbForm`` at all."""
    f = feats(token)
    return f.get("VerbForm") == "Fin" or (not f.get("VerbForm") and bool(f.get("Mood")))


def finite_form(head: Any) -> Any | None:
    """The finite verb of a predicate: the head itself, or the auxiliary /
    copula of a participle or a nominal predicate ("territa *est*")."""
    return next((t for t in _predicate_forms(head) if _is_finite(t)), None)


def mood(head: Any) -> str:
    """The mood of a predicate's finite verb, ``""`` when it has none."""
    fin = finite_form(head)
    return feats(fin).get("Mood", "") if fin is not None else ""


def is_passive(verb: Any) -> bool:
    """Passive in sense, not only in form: a deponent (lemma in *-or*) is
    tagged ``Voice=Pass`` and still takes an object."""
    return (feats(verb).get("Voice") == "Pass"
            and not str(getattr(verb, "lemma_", "")).lower().endswith("or"))


def _agree(a: Any, b: Any, keys: tuple[str, ...]) -> bool:
    """No feature both tokens carry differs."""
    fa, fb = feats(a), feats(b)
    return all(fa[k] == fb[k] for k in keys if fa.get(k) and fb.get(k))


def preposition_of(token: Any) -> Any | None:
    """The preposition governing a word: its own ``case`` child, or that of
    a modifier in its case standing before it ("ad effeminandos *animos*",
    "pro caris … *Argis*")."""
    carriers = [token] + [c for c in children(token)
                          if c.i < token.i and getattr(c, "pos_", "") not in NOMINAL_POS
                          and _agree(c, token, ("Case",))]
    for carrier in carriers:
        for c in children(carrier):
            if base_dep(c) == "case" and getattr(c, "pos_", "") == "ADP":
                return c
    return None


def in_prepositional_phrase(token: Any) -> bool:
    """A preposition governs the word (:func:`preposition_of`), or is its
    enclitic: *secum*, *nobiscum*."""
    form, lemma = str(getattr(token, "text", "")).lower(), str(getattr(token, "lemma_", "")).lower()
    if getattr(token, "pos_", "") == "PRON" and form.endswith("cum") and not lemma.endswith("cum"):
        return True
    return preposition_of(token) is not None


def consistent(token: Any) -> bool:
    """No adjective hung on the word disagrees with it. Where one does
    ("animis caelestibus *irae*"), the word's tag or the arc is wrong, and
    its function is not to be asked."""
    return all(plausible("amod", c, token) for c in children(token) if base_dep(c) == "amod")


def plausible(relation: str, dependent: Any, head: Any) -> bool:
    """Does the morphology bear out an arc the parser reports?

    - ``obj``: a noun or pronoun in the accusative, not a relative /
      interrogative, not inside a prepositional phrase, and not on a
      passive verb;
    - ``nsubj``: a nominative agreeing in number (and, with a first- or
      second-person verb, in person) with the finite verb (a singular with
      conjuncts may take a plural), or the accusative subject of an
      infinitive; never a verb form, the "subject" of a bare participle, or
      a word inside a prepositional phrase;
    - ``amod``: an adjective, determiner or participle on a noun or pronoun,
      the two agreeing in case, number and gender (and both or neither
      carrying a case);
    - ``acl:relcl``: ``dependent`` is the relative pronoun, ``head`` its
      antecedent: the antecedent has a gender, and the pronoun shares it and
      the antecedent's number.

    Other relations are not checked, and a token with no features at all (no
    morph layer) cannot be: it passes.
    """
    relation = relation if relation == "acl:relcl" else relation.split(":", 1)[0]
    f = feats(dependent)
    if relation in ("obj", "nsubj") and in_prepositional_phrase(dependent):
        return False
    if relation == "obj":
        if getattr(dependent, "pos_", "") not in NOMINAL_POS or is_wh(dependent) or is_passive(head):
            return False
        return not f or f.get("Case") == "Acc"
    if relation == "nsubj":
        if getattr(dependent, "pos_", "") in VERBAL_POS:
            return False
        forms = [feats(t).get("VerbForm") for t in _predicate_forms(head)]
        fin = finite_form(head)
        if fin is None and "Inf" in forms:
            # Accusative and infinitive: the one subject that is not nominative.
            return not f or f.get("Case") == "Acc"
        if fin is None and any(forms):
            return False
        if f and f.get("Case") != "Nom":
            return False
        person = feats(fin).get("Person") if fin is not None else None
        if f and person in ("1", "2") and not is_wh(dependent) and f.get("Person") != person:
            return False                 # "tum ille, faciam, inquit": not *ille faciam*
        number, verb_number = f.get("Number"), feats(fin).get("Number") if fin is not None else None
        if not number or not verb_number or number == verb_number:
            return True
        return (number, verb_number) == ("Sing", "Plur") and any(
            base_dep(c) == "conj" for c in children(dependent))
    if relation == "amod":
        return (getattr(head, "pos_", "") in NOMINAL_POS
                and getattr(dependent, "pos_", "") not in NOMINAL_POS
                and bool(f.get("Case")) == bool(feats(head).get("Case"))
                and _agree(dependent, head, ("Case", "Number", "Gender")))
    if relation == "acl:relcl":
        h = feats(head)
        if not h:
            return True
        if not h.get("Gender") or (h["Gender"] != "Com" and h["Gender"] != f.get("Gender")):
            return False
        return not h.get("Number") or h["Number"] == f.get("Number")
    return True


def genitive_modifier(noun: Any) -> Any | None:
    """The genitive that answers "whose?" asked of ``noun``, or None.

    Asked of nouns only: a genitive on a pronoun is partitive ("quid
    consili", "nihil horum"). Not across a coordinator ("reliquias Danaum
    atque immitis Achilli": the second genitive is coordinated with the
    first, whatever the arc says), and not where an adjective disagrees with
    either word.
    """
    if getattr(noun, "pos_", "") not in ("NOUN", "PROPN"):
        return None
    genitive = next((c for c in children(noun)
                     if base_dep(c) == "nmod" and feats(c).get("Case") == "Gen"), None)
    if genitive is None or not consistent(noun) or not consistent(genitive):
        return None
    first, last = sorted((noun.i, genitive.i))
    if any(base_dep(t) == "cc" and first < t.i < last for t in subtree(noun)):
        return None
    return genitive


def relative_antecedent(pronoun: Any, clause: Any) -> Any | None:
    """The word a relative pronoun agrees with, or None when the parse does
    not show one.

    Usually the head of the relative clause; when that disagrees, a name
    standing with it in the same case ("flumine *Rheno*, qui": the river is
    masculine, *flumen* is not). A coordinated nominal between the two makes
    the antecedent a guess ("lacu Lemanno et flumine Rhodano, qui"): None.
    """
    head = getattr(clause, "head", None)
    if head is None or head.i == clause.i:
        return None
    if any(base_dep(t) == "conj" and getattr(t, "pos_", "") in NOMINAL_POS
           for t in subtree(head) if head.i < t.i < pronoun.i):
        return None
    if plausible("acl:relcl", pronoun, head):
        return head
    for name in children(head):
        if (base_dep(name) in ("flat", "appos") and name.i < pronoun.i
                and _agree(name, head, ("Case",)) and plausible("acl:relcl", pronoun, name)):
            return name
    return None
