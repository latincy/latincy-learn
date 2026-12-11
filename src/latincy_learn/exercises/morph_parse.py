"""Morphology parse drill: quiz the morphological features of a token.

A projection of an annotation layer we already produce — the per-token
``morph`` features (Case, Number, Tense, ...). No new NLP: the model has already
tagged the token; this exercise just asks the learner to recover the tags.

Deterministic to grade: the learner submits ``{feature: value}`` and it is
compared against the token's morphology, so the served path needs no model.

Two departures from the raw UD tags:

- **Tense** is asked in the traditional names LatinCy's ``remorpher`` writes
  to ``token._.remorph`` (present, imperfect, future, perfect, pluperfect,
  future perfect). UD files the imperfect and the perfect both under
  ``Tense=Past`` and separates them by ``Aspect``, so the raw tag cannot be
  the answer key. See :func:`traditional_tense`.
- **VerbForm** is never asked. It is the prior the question stands on — a
  parse of person, number, tense, mood and voice presumes a finite verb — so
  it is carried as ``given`` and decides which features are asked.
"""
from __future__ import annotations

from typing import Any

from latincy_learn import display as dsp
from latincy_learn.base import ErrorType, Exercise, ExerciseResult

# UD value inventory per feature — used to build answer options (distractors).
MORPH_VALUES: dict[str, list[str]] = {
    "Case": ["Nom", "Gen", "Dat", "Acc", "Abl", "Voc", "Loc"],
    "Number": ["Sing", "Plur"],
    "Gender": ["Masc", "Fem", "Neut"],
    "Tense": ["present", "imperfect", "future", "perfect", "pluperfect", "future perfect"],
    "Mood": ["Ind", "Sub", "Imp"],
    "Voice": ["Act", "Pass"],
    "Person": ["1", "2", "3"],
    "Degree": ["Pos", "Cmp", "Sup"],
}

#: UD ``(Tense, Aspect)`` -> traditional tense name: the ``remorpher``'s table
#: (latincy-pipelines ``scripts/functions.py``), kept as a function of the
#: features so the modelless substrate path names tenses the same way.
_REMORPH: dict[tuple[str, str], str] = {
    ("Pres", "Imp"): "present",
    ("Past", "Imp"): "imperfect",
    ("Fut", "Imp"): "future",
    ("Past", "Perf"): "perfect",
    ("Pqp", "Perf"): "pluperfect",
    ("Fut", "Perf"): "future perfect",
}
#: Tenses that need no Aspect to be named (the model often omits it on these;
#: ``Imp`` is the generator's spelling of the imperfect).
_TENSE_ALONE: dict[str, str] = {"Pres": "present", "Pqp": "pluperfect", "Imp": "imperfect"}


def traditional_tense(feats: dict[str, str]) -> str | None:
    """The traditional name of a finite form's tense, or None if undecidable.

    ``Tense=Past`` or ``Tense=Fut`` without an Aspect could be either of two
    tenses; those return None and the Tense row is not asked.
    """
    tense = feats.get("Tense")
    if tense in _TENSE_ALONE:
        return _TENSE_ALONE[tense]
    return _REMORPH.get((tense or "", feats.get("Aspect") or ""))


def given_verb_form(feats: dict[str, str]) -> str | None:
    """The VerbForm a parse question takes as given (None for non-verbal tokens)."""
    return feats.get("VerbForm")


# Canonical parsing orders (the order students recite features in).
#   Nominals (noun/adj/pron/participle): Gender, Number, Case, (Degree)
#   Verbs:                               Person, Number, Tense, Mood, Voice
# A participle carries both, so it reads G-N-C then the verbal remainder.
_NOMINAL_ORDER: tuple[str, ...] = ("Gender", "Number", "Case", "Degree")
_VERBAL_ORDER: tuple[str, ...] = ("Person", "Number", "Tense", "Mood", "Voice")

# All features we quiz at all (membership only — display order is decided
# per-token by :func:`_ordered_features`).
QUIZ_FEATURES: tuple[str, ...] = tuple(dict.fromkeys(_NOMINAL_ORDER + _VERBAL_ORDER))


def _ordered_features(present: list[str]) -> list[str]:
    """Order a token's quizable features by Latin parsing convention.

    Nominal (has Case or Gender) -> Gender, Number, Case, Degree, then any verbal
    features. Otherwise verbal -> Person, Number, Tense, Mood, Voice.
    """
    have = set(present)
    is_nominal = "Case" in have or "Gender" in have
    primary = _NOMINAL_ORDER if is_nominal else _VERBAL_ORDER
    secondary = _VERBAL_ORDER if is_nominal else _NOMINAL_ORDER
    order = list(primary) + [f for f in secondary if f not in primary]
    return [f for f in order if f in have]

# Accept full feature-value names as well as UD abbreviations.
_VALUE_SYNONYMS: dict[str, str] = {
    "nominative": "nom", "genitive": "gen", "dative": "dat",
    "accusative": "acc", "ablative": "abl", "vocative": "voc", "locative": "loc",
    "singular": "sing", "plural": "plur",
    "masculine": "masc", "feminine": "fem", "neuter": "neut",
    "indicative": "ind", "subjunctive": "sub", "imperative": "imp",
    "active": "act", "passive": "pass",
    "positive": "pos", "comparative": "cmp", "superlative": "sup",
    "first": "1", "second": "2", "third": "3",
}

# Typed abbreviations accepted for a tense. Bare "past" is not one: it does
# not say which of imperfect / perfect is meant.
_TENSE_SYNONYMS: dict[str, str] = {
    "pres": "present",
    "imp": "imperfect", "impf": "imperfect", "imperf": "imperfect",
    "fut": "future",
    "perf": "perfect", "pf": "perfect",
    "pqp": "pluperfect", "plup": "pluperfect", "plpf": "pluperfect",
    "futperf": "future perfect", "fut perf": "future perfect", "fut. perf.": "future perfect",
}


def _norm(value: str, feature: str | None = None) -> str:
    """Normalize a feature value: lowercase, full name -> abbreviation.

    Tense values are traditional names; pass ``feature="Tense"`` to accept
    their abbreviations ("Imp" there is the imperfect, not the imperative).
    """
    v = str(value).strip().lower()
    if feature == "Tense":
        return _TENSE_SYNONYMS.get(v, v)
    return _VALUE_SYNONYMS.get(v, v)


class MorphParseExercise(Exercise):
    """Ask the learner to parse a token's morphology (Case, Number, ...)."""

    REQUIRED_LAYERS = frozenset({"morph"})

    def __init__(self, nlp: Any = None, **kwargs: Any) -> None:
        super().__init__(nlp=nlp, **kwargs)
        self._doc: Any = None
        self._target_idx: int = 0
        self._target_token: Any = None
        self._sentence_text: str = ""
        self._form: str = ""
        self._expected: dict[str, str] = {}
        self._given: dict[str, str] = {}

    def prepare(  # type: ignore[override]
        self,
        sentence: str,
        target_idx: int = 0,
        features: list[str] | None = None,
    ) -> None:
        self._sentence_text = sentence
        self._target_idx = target_idx

        if self.nlp:
            self._doc = self.nlp(sentence)
            self._target_token = self._doc[target_idx]
            self._form = dsp.surface(self._target_token)
            morph = self._target_token.morph.to_dict()
        else:
            morph = {}

        # VerbForm is the stated prior, never a row; Tense is asked by its
        # traditional name, and not at all when the tags leave it undecided.
        verb_form = given_verb_form(morph)
        self._given = {"VerbForm": verb_form} if verb_form else {}
        morph = {f: v for f, v in morph.items() if f != "Tense"}
        tense = traditional_tense(self._target_token.morph.to_dict()) if self.nlp else None
        if tense:
            morph["Tense"] = tense

        # Features the token actually carries and that we can build options for.
        candidate = [
            f for f in (features if features is not None else QUIZ_FEATURES)
            if f in morph and f in MORPH_VALUES
        ]
        # Order by Latin parsing convention (nominal G-N-C / verbal P-N-T-M-V),
        # unless the caller passed an explicit feature order.
        ordered = candidate if features is not None else _ordered_features(candidate)
        self._expected = {f: morph[f] for f in ordered}
        self._prepared = True

    def present(self) -> dict[str, Any]:
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")
        if self._doc:
            sentence = dsp.sentence_text(self._doc)
        else:
            sentence = self._sentence_text
        features = list(self._expected.keys())
        return {
            "type": "morph_parse",
            # Clean sentence; the UI highlights ``form`` (no [brackets]).
            "sentence": sentence,
            "form": self._form,
            "target_index": self._target_idx,
            "features": features,
            "options": {f: MORPH_VALUES[f] for f in features},
            # What the question takes as known, e.g. {"VerbForm": "Fin"}.
            "given": dict(self._given),
            "instruction": f"Parse the morphology of '{self._form}'.",
        }

    def evaluate(self, answer: Any) -> ExerciseResult:  # type: ignore[override]
        if not self._prepared:
            raise RuntimeError("Exercise not prepared. Call prepare() first.")

        given = self._coerce_answer(answer)
        per_feature = {
            f: (_norm(given.get(f, ""), f) == _norm(v, f))
            for f, v in self._expected.items()
        }
        correct_count = sum(1 for ok in per_feature.values() if ok)
        total = len(self._expected)
        all_correct = total > 0 and correct_count == total

        self._result = ExerciseResult(
            correct=all_correct,
            expected=self.expected_str,
            received=str(answer),
            error_type=ErrorType.CORRECT if all_correct else ErrorType.UNKNOWN,
            detail={
                "per_feature": per_feature,
                "correct_count": correct_count,
                "total": total,
                "accuracy": correct_count / total if total > 0 else 0.0,
                "expected_morph": dict(self._expected),
            },
        )
        return self._result

    @staticmethod
    def _coerce_answer(answer: Any) -> dict[str, str]:
        """Accept a dict, or a 'Case=Abl, Number=Plur' string."""
        if isinstance(answer, dict):
            return {str(k): str(v) for k, v in answer.items()}
        parsed: dict[str, str] = {}
        for part in str(answer).replace(";", ",").split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                parsed[k.strip()] = v.strip()
        return parsed

    @property
    def expected_str(self) -> str:
        """Human-readable expected parse, e.g. 'Case=Abl, Number=Plur'."""
        return ", ".join(f"{f}={v}" for f, v in self._expected.items())

    def feedback(self) -> dict[str, Any]:
        if not self._result:
            raise RuntimeError("Call evaluate() first.")
        if self._result.correct:
            return {"message": "Correct parse!", "correct": True}
        detail = self._result.detail
        return {
            "message": f"The correct parse is: {self.expected_str}",
            "correct": False,
            "correct_count": detail["correct_count"],
            "total": detail["total"],
            "expected_morph": dict(self._expected),
        }
