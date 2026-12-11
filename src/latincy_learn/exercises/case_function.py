"""Case function: name the job a highlighted noun does in its sentence.

D'Ooge §34 ("give the number and case, and the use"), §43a / §50a (which
dative / ablative relations), §47 (point out the objects and the genitive of
the possessor). A projection of morph (Case) + syntax (deprel, case-marking
preposition, copula).

The label set stops at what the parser distinguishes. UD files every bare
ablative — means, manner, time, separation, absolute — under ``obl``, so
this drill says "ablative (adverbial)" rather than pretending to tell
them apart; a finer ablative classifier would extend :data:`FUNCTIONS`.
"""
from __future__ import annotations

import random
from typing import Any

from latincy_learn import syntax as syn
from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction

#: Function key -> label shown to the learner. Standard school-grammar
#: terms; the wording is Patrick's to confirm (pedagogically consequential:
#: "possessive genitive" vs "genitive of possession", etc.).
FUNCTIONS: dict[str, str] = {
    "subject": "subject",
    "predicate_nominative": "predicate nominative",
    "apposition": "apposition",
    "direct_object": "direct object",
    "indirect_object": "indirect object",
    "dative_other": "dative (other use)",
    "genitive_modifier": "genitive modifier",
    "ablative_adverbial": "ablative (adverbial)",
    "object_of_preposition": "object of a preposition",
    "vocative": "vocative (address)",
}

#: Plausible confusions per case: distractors come from here first, so the
#: choice is between uses of the *same* case, not trivially different ones.
_CONFUSABLE: dict[str, tuple[str, ...]] = {
    "Nom": ("subject", "predicate_nominative", "apposition", "vocative"),
    "Acc": ("direct_object", "object_of_preposition", "apposition", "subject"),
    "Dat": ("indirect_object", "dative_other", "ablative_adverbial", "direct_object"),
    "Gen": ("genitive_modifier", "dative_other", "direct_object", "apposition"),
    "Abl": ("ablative_adverbial", "object_of_preposition", "dative_other", "subject"),
    "Voc": ("vocative", "subject", "apposition", "direct_object"),
}


# Prepositions with one case only: a "prepositional phrase" in the other case
# is a preposition attached to the wrong word ("ab oris *Italiam*").
_ABL_ONLY = frozenset("a ab abs cum de e ex pro sine prae coram".split())
_ACC_ONLY = frozenset("""ad ante apud circa circum contra erga extra infra inter intra iuxta ob
    penes per post praeter prope propter secundum supra trans ultra""".split())


def _governs(preposition: Any, case: str) -> bool:
    lemma = str(getattr(preposition, "lemma_", "")).lower()
    return not (lemma in _ABL_ONLY and case != "Abl") and not (lemma in _ACC_ONLY and case != "Acc")


def _cum_clause(token: Any, preposition: Any) -> bool:
    """"cum patria pulsus esset": *cum* before a noun in a subjunctive clause
    that has no other conjunction is the conjunction, whatever the tagger
    made of it, and the noun is not its object."""
    head = token.head
    return (
        str(getattr(preposition, "lemma_", "")).lower() == "cum"
        and syn.mood(head) == "Sub"
        and not any(syn.base_dep(c) == "mark" for c in syn.children(head))
    )


def classify(token: Any) -> str | None:
    """The function key of a nominal token, or None when the parse doesn't say
    (or says what the morphology does not bear out: ``syntax.plausible``)."""
    f = syn.feats(token)
    case = f.get("Case", "")
    rel = syn.base_dep(token)
    if not case or not syn.consistent(token):
        return None
    if case == "Voc" or rel == "vocative":
        return "vocative"
    preposition = syn.preposition_of(token)
    if preposition is not None:
        sound = _governs(preposition, case) and not _cum_clause(token, preposition)
        return "object_of_preposition" if sound else None
    if syn.in_prepositional_phrase(token):
        return None                      # "secum": the tagger's case for it is a guess
    head = token.head
    if rel == "nsubj" and case == "Nom":
        # Two subjects on one verb: one is a predicate nominative the parser
        # filed as a subject ("avus eius Acrisius appellabatur"), and which
        # one is a guess.
        rivals = [c for c in syn.children(head)
                  if syn.base_dep(c) == "nsubj" and syn.plausible("nsubj", c, head)]
        return "subject" if len(rivals) == 1 and syn.plausible("nsubj", token, head) else None
    if syn.has_copula(token) and case == "Nom":
        # A predicate needs its nominative subject in view: in "hic currus
        # fuit" the noun with the copula is the subject.
        named = any(syn.base_dep(c) == "nsubj" and syn.feats(c).get("Case") == "Nom"
                    and syn.plausible("nsubj", c, token) for c in syn.children(token))
        return "predicate_nominative" if named else None
    objects = sum(1 for c in syn.children(head) if syn.base_dep(c) == "obj")
    if rel == "obj" and case == "Acc":
        # Two accusatives on one verb: one may be a predicate accusative
        # ("Perseum adhuc infantem", "tranquillum fecit mare").
        return "direct_object" if objects == 1 and syn.plausible("obj", token, head) else None
    if rel == "iobj" and case == "Dat":
        return "indirect_object"
    if rel == "obl" and case in ("Dat", "Abl"):
        # Dative and ablative plural are one form; for a pronoun ("iis sedem
        # dedit") the tagger's choice between them is not to be keyed.
        if getattr(token, "pos_", "") == "PRON" and f.get("Number") == "Plur":
            return None
        # A dative beside an accusative object may be the indirect object
        # the parser did not label ("regi gratias egit").
        if case == "Dat":
            return None if objects else "dative_other"
        return "ablative_adverbial"
    if rel == "nmod" and case == "Gen":
        return "genitive_modifier"
    if rel == "appos":
        # "Perseus filius erat Iovis": a copula under the "appositive" makes
        # it the predicate, not an apposition.
        return None if any(syn.base_dep(t) == "cop" for t in syn.subtree(token)) else "apposition"
    return None


class CaseFunctionExercise(Exercise):
    """Choose the function of the highlighted word."""

    TYPE_NAME = "case_function"
    REQUIRED_LAYERS = frozenset({"morph", "syntax"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._target: int = 0
        self._function: str = ""
        self._options: list[str] = []
        self._case: str = ""

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        target_idx: int,
        function: str,
        case: str = "",
        n_options: int = 4,
    ) -> None:
        if function not in FUNCTIONS:
            raise ValueError(f"unknown function {function!r}")
        self._tokens = list(tokens)
        self._target = target_idx
        self._function = function
        self._case = case
        pool = [f for f in _CONFUSABLE.get(case, ()) if f != function]
        rest = [f for f in FUNCTIONS if f != function and f not in pool]
        random.shuffle(rest)
        choices = [function] + (pool + rest)[: n_options - 1]
        random.shuffle(choices)
        self._options = [FUNCTIONS[f] for f in choices]
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "case_function",
            "tokens": list(self._tokens),
            "target_index": self._target,
            "form": self._tokens[self._target],
            "options": list(self._options),
            "instruction": instruction("case_function"),
        }

    def evaluate(self, answer: str) -> ExerciseResult:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        received = str(answer).strip()
        expected = FUNCTIONS[self._function]
        correct = received.lower() in (expected.lower(), self._function)
        self._result = ExerciseResult(
            correct=correct,
            expected=expected,
            received=received,
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"function": self._function, "case": self._case},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self._result.expected}", "correct": False,
                "expected": self._result.expected}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {
            "tokens": presentation["tokens"],
            "target_index": presentation["target_index"],
            "options": presentation["options"],
            "instruction": presentation.get("instruction", ""),
        }
        base["correct_answer"] = FUNCTIONS[self._function]
        base["metadata"] = {"function": self._function, "case": self._case}
        return base
