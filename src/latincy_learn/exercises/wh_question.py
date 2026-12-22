"""WH question: a Latin question on the sentence, answered from the sentence.

The backbone of the direct-method books — Initium's EXERCITATIO, Ora
Maritima's conversations, A New Latin Primer's question blocks, D'Ooge §40
("Translate the questions and answer them in Latin"). Here the question is
generated from the parse: a subject / object / indirect object of the main
verb is replaced by the interrogative in the matching case (and, for a
subject, the matching number) and fronted — "Danae filium Perseum peperit"
-> "Quis filium Perseum peperit?" — and the learner answers by clicking the
answer in the sentence. Needs the syntax and morph layers.

quis/quem (persons) vs quid (things) needs animacy, which UD does not
encode. So a nominal is asked about only when its animacy is known:
- a named entity -> person (quis/quem; plural subject qui, feminine quae);
- a neuter -> thing (quid; plural subject quae);
- a lemma in :data:`ANIMATE_LEMMAS` -> person.
A coordinated subject or object is not asked about.
Any other masculine/feminine common noun is skipped rather than guessed
("Quem … dedit? — arcam" would be wrong Latin). The basis is recorded in the
exercise metadata (``interrogative_basis``). An animacy resource (a lexicon
feature, or WSD senses) would widen coverage — see the scope notes.
"""
from __future__ import annotations

from typing import Any

from latincy_learn.base import ErrorType, Exercise, ExerciseResult
from latincy_learn.catalog import instruction

#: Relations a wh_question may ask about, and the case each one expects.
QUESTION_RELATIONS: dict[str, str] = {"nsubj": "Nom", "obj": "Acc", "iobj": "Dat"}

#: Common nouns denoting persons (and gods), for quis/quem. A curated seed
#: list from beginners' readers; extend freely.
ANIMATE_LEMMAS: frozenset[str] = frozenset("""
    agricola amica amicus ancilla avia avus civis comes coniunx consul custos
    dea deus discipula discipulus domina dominus dux femina filia filius frater
    hospes hostis imperator incola iuvenis legatus liberi magister magistra
    maritus mater miles nauta nepos nuntius pater poeta populus princeps puella
    puer regina rex senator senex servus serva socius soror uxor vir virgo
""".split())


def animacy_basis(token: Any) -> str | None:
    """Why a nominal can be asked about (``entity`` / ``neuter`` /
    ``animate_lemma``), or None when its animacy is unknown."""
    feats = token.morph.to_dict()
    if feats.get("Gender") == "Neut":
        return "neuter"
    if getattr(token, "ent_type_", "") in ("PERSON", "NORP"):
        return "entity"
    if str(getattr(token, "lemma_", "")).lower() in ANIMATE_LEMMAS:
        return "animate_lemma"
    return None


def interrogative(case: str, number: str, gender: str, relation: str) -> str | None:
    """The interrogative pronoun standing in for a nominal (lower-case).

    Subjects agree with their verb, so a plural subject is asked with the
    plural (``qui`` masc., ``quae`` fem. and neut.); objects are asked with the singular, which is
    how the question is posed regardless of the answer's number.
    """
    neuter = gender == "Neut"
    if case == "Nom":
        if relation == "nsubj" and number == "Plur":
            return "quae" if gender in ("Fem", "Neut") else "qui"
        return "quid" if neuter else "quis"
    if case == "Acc":
        return "quid" if neuter else "quem"
    if case == "Dat":
        return "cui"
    if case == "Gen":
        return "cuius"
    return None


class WhQuestionExercise(Exercise):
    """Answer a generated Latin question by clicking the answer in the sentence."""

    TYPE_NAME = "wh_question"
    REQUIRED_LAYERS = frozenset({"syntax", "morph"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._tokens: list[str] = []
        self._question: str = ""
        self._answer_indices: list[int] = []
        self._answer_head: int = 0
        self._relation: str = ""
        self._basis: str = ""

    def prepare(  # type: ignore[override]
        self,
        tokens: list[str],
        question: str,
        answer_indices: list[int],
        answer_head: int,
        relation: str,
        basis: str = "",
    ) -> None:
        if answer_head not in answer_indices:
            raise ValueError("answer_head must be one of answer_indices")
        self._tokens = list(tokens)
        self._question = question
        self._answer_indices = sorted(answer_indices)
        self._answer_head = answer_head
        self._relation = relation
        self._basis = basis
        self._prepared = True

    @property
    def answer(self) -> str:
        return " ".join(self._tokens[i] for i in self._answer_indices)

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        return {
            "type": "wh_question",
            "tokens": list(self._tokens),
            "question": self._question,
            "relation": self._relation,
            "instruction": instruction("wh_question"),
        }

    def evaluate(self, answer: Any) -> ExerciseResult:  # type: ignore[override]
        """``answer``: a token index (any word of the answer phrase counts) or text."""
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        if isinstance(answer, int) or str(answer).strip().isdigit():
            idx = int(answer)
            correct = idx in self._answer_indices
            received = self._tokens[idx] if 0 <= idx < len(self._tokens) else str(answer)
        else:
            received = " ".join(str(answer).split())
            low = received.lower()
            correct = low == self.answer.lower() or low == self._tokens[self._answer_head].lower()
        self._result = ExerciseResult(
            correct=correct,
            expected=self.answer,
            received=received,
            error_type=ErrorType.CORRECT if correct else ErrorType.UNKNOWN,
            detail={"relation": self._relation, "question": self._question},
        )
        return self._result

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct!", "correct": True}
        return {"message": f"Expected: {self.answer}", "correct": False, "expected": self.answer}

    def serialize(self, base: dict[str, Any], presentation: dict[str, Any]) -> dict[str, Any]:
        base["display"] = {
            "tokens": presentation["tokens"],
            "question": presentation["question"],
            "instruction": presentation.get("instruction", ""),
        }
        base["correct_indices"] = list(self._answer_indices)
        base["correct_index"] = self._answer_head
        base["correct_answer"] = self.answer
        base["metadata"] = {"relation": self._relation, "interrogative_basis": self._basis}
        return base
