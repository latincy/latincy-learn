"""Exercise bank serialization and generation."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from latincy_learn.base import Exercise
from latincy_learn.display import surface
from latincy_learn.dynamics.components import stamp
from latincy_learn.exercises.cloze import ClozeExercise
from latincy_learn.exercises.column_match import ColumnMatchExercise
from latincy_learn.exercises.dep_click import DependencyClickExercise
from latincy_learn.exercises.double_cloze import DoubleClozeExercise
from latincy_learn.exercises.free_response_cloze import FreeResponseClozeExercise
from latincy_learn.exercises.free_translation import FreeTranslationExercise
from latincy_learn.exercises.match_madness import MatchMadnessExercise
from latincy_learn.exercises.semantic_pair_cloze import SemanticPairClozeExercise
from latincy_learn.exercises.morph_parse import MorphParseExercise
from latincy_learn.exercises.odd_one_out import OddOneOutExercise
from latincy_learn.exercises.who_is_who import WhoIsWhoExercise
# Exercise creation is delegated to generation.generate_exercises_from_sentences;
# imported lazily inside generate_bank to avoid a heavy import at module load.


def serialize_exercise(exercise: Exercise, exercise_id: str) -> dict[str, Any]:
    """Serialize a prepared exercise to a JSON-compatible dict.

    The returned dict contains all data needed to present, evaluate,
    and analyze the exercise without any NLP pipeline.
    """
    presentation = exercise.present()
    exercise_type = presentation["type"]

    base: dict[str, Any] = {
        "id": exercise_id,
        "type": exercise_type,
    }

    # Newer types carry their own serializer next to their logic.
    own = getattr(exercise, "serialize", None)
    if callable(own):
        return _with_glue(own(base, presentation), exercise)
    return _with_glue(_serialize_known(base, exercise, presentation), exercise)


def _with_glue(item: dict[str, Any], exercise: Exercise) -> dict[str, Any]:
    """Add ``display.glue`` / ``display.source_glue``: the token indices
    written onto the token before them (split enclitics). Only when there
    are any, so cards without enclitics keep their shape and their ids."""
    display = item.get("display")
    if not isinstance(display, dict):
        return item
    for attr, tokens_key in (("glue", "tokens"), ("source_glue", "source")):
        glue = [int(i) for i in getattr(exercise, attr, ()) or ()]
        if glue and isinstance(display.get(tokens_key), list):
            display[attr] = glue
    return item


def _serialize_known(
    base: dict[str, Any],
    exercise: Exercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:

    if isinstance(exercise, ClozeExercise):
        return _serialize_cloze(base, exercise, presentation)

    if isinstance(exercise, FreeResponseClozeExercise):
        return _serialize_free_response(base, exercise, presentation)

    if isinstance(exercise, MatchMadnessExercise):
        return _serialize_match_madness(base, exercise, presentation)

    if isinstance(exercise, ColumnMatchExercise):
        return _serialize_column_match(base, exercise, presentation)

    if isinstance(exercise, SemanticPairClozeExercise):
        return _serialize_semantic_pair(base, exercise, presentation)

    if isinstance(exercise, FreeTranslationExercise):
        return _serialize_free_translation(base, exercise, presentation)

    if isinstance(exercise, MorphParseExercise):
        return _serialize_morph_parse(base, exercise, presentation)

    if isinstance(exercise, DoubleClozeExercise):
        return _serialize_double_cloze(base, exercise, presentation)

    if isinstance(exercise, DependencyClickExercise):
        return _serialize_dep_click(base, exercise, presentation)

    if isinstance(exercise, WhoIsWhoExercise):
        return _serialize_who_is_who(base, exercise, presentation)

    if isinstance(exercise, OddOneOutExercise):
        return _serialize_odd_one_out(base, exercise, presentation)

    raise ValueError(f"Unknown exercise type: {type(exercise).__name__}")


def _serialize_cloze(
    base: dict[str, Any],
    exercise: ClozeExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    correct = surface(exercise._target_token) if exercise._target_token else ""
    options = presentation["options"]

    base["display"] = {
        "sentence": presentation["sentence"],
        "options": options,
        "instruction": presentation.get("instruction", ""),
    }
    base["correct_answer"] = correct
    base["correct_index"] = options.index(correct) if correct in options else -1
    base["metadata"] = {
        "target_lemma": exercise._target_token.lemma_ if exercise._target_token else "",
        "target_pos": exercise._target_token.pos_ if exercise._target_token else "",
        "target_morph": (
            exercise._target_token.morph.to_dict() if exercise._target_token else {}
        ),
    }
    return base


def _serialize_free_response(
    base: dict[str, Any],
    exercise: FreeResponseClozeExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    correct = surface(exercise._target_token) if exercise._target_token else ""
    base["display"] = {
        "sentence": presentation["sentence"],
        "instruction": presentation.get("instruction", ""),
    }
    if presentation.get("cue"):
        base["display"]["cue"] = dict(presentation["cue"])
    base["correct_answer"] = correct
    if len(exercise.accepted) > 1:      # only then: other cards keep their shape and ids
        base["accepted"] = exercise.accepted
    base["metadata"] = {
        "target_lemma": exercise._target_token.lemma_ if exercise._target_token else "",
        "target_pos": exercise._target_token.pos_ if exercise._target_token else "",
        "target_morph": (
            exercise._target_token.morph.to_dict() if exercise._target_token else {}
        ),
    }
    return base


def _serialize_column_match(
    base: dict[str, Any],
    exercise: ColumnMatchExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    base["display"] = {
        "l2_column": presentation["l2_column"],
        "l1_column": presentation["l1_column"],
        "instruction": presentation.get("instruction", ""),
    }
    base["pairs"] = [{"form": f, "lemma": l} for f, l in exercise._pairs]
    base["metadata"] = {}
    return base


def _serialize_match_madness(
    base: dict[str, Any],
    exercise: MatchMadnessExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    base["display"] = {
        "l2_column": presentation["l2_column"],
        "l1_column": presentation["l1_column"],
        "time_limit": exercise.time_limit,
        "instruction": presentation.get("instruction", ""),
    }
    base["pairs"] = [{"form": f, "lemma": l} for f, l in exercise._pairs]
    base["metadata"] = {}
    return base


def _serialize_semantic_pair(
    base: dict[str, Any],
    exercise: SemanticPairClozeExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    base["display"] = {
        "sentence": presentation["sentence"],
        "options_a": presentation["options_a"],
        "options_b": presentation["options_b"],
        "instruction": presentation.get("instruction", ""),
    }
    base["correct_answer_a"] = exercise._target_a
    base["correct_answer_b"] = exercise._target_b
    base["metadata"] = {
        "ppmi_score": exercise._ppmi_score,
    }
    return base


def _serialize_free_translation(
    base: dict[str, Any],
    exercise: FreeTranslationExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    base["display"] = {
        "sentence": presentation["sentence"],
        "glosses": presentation["glosses"],
        "instruction": presentation.get("instruction", ""),
    }
    base["correct_answer"] = exercise._target_word
    base["metadata"] = {
        "target_lemma": exercise._target_lemma,
    }
    if exercise._target_token:
        base["metadata"]["target_pos"] = exercise._target_token.pos_
        base["metadata"]["target_morph"] = exercise._target_token.morph.to_dict()
    return base


def _serialize_morph_parse(
    base: dict[str, Any],
    exercise: MorphParseExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    base["display"] = {
        "sentence": presentation["sentence"],
        "form": presentation["form"],
        "features": presentation["features"],
        "options": presentation["options"],
        "given": presentation.get("given", {}),
        "instruction": presentation.get("instruction", ""),
    }
    # The deterministic grading key (served with no NLP).
    base["expected_morph"] = dict(exercise._expected)
    # Human-readable form for previews / fallbacks.
    base["correct_answer"] = exercise.expected_str
    base["metadata"] = {
        "target_lemma": exercise._target_token.lemma_ if exercise._target_token else "",
        "target_pos": exercise._target_token.pos_ if exercise._target_token else "",
    }
    return base


def _serialize_double_cloze(
    base: dict[str, Any],
    exercise: DoubleClozeExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    tok_a, tok_b = exercise._target_tokens
    base["display"] = {
        "sentence": presentation["sentence"],
        "options_a": presentation["options_a"],
        "options_b": presentation["options_b"],
        "contrast_feature": presentation.get("contrast_feature", ""),
        "instruction": presentation.get("instruction", ""),
    }
    base["correct_answer_a"] = surface(tok_a) if tok_a else ""
    base["correct_answer_b"] = surface(tok_b) if tok_b else ""
    base["correct_answer"] = f"{base['correct_answer_a']}|{base['correct_answer_b']}"
    base["metadata"] = {
        "contrast_feature": presentation.get("contrast_feature", ""),
        "lemma_a": tok_a.lemma_ if tok_a else "",
        "lemma_b": tok_b.lemma_ if tok_b else "",
        "morph_a": tok_a.morph.to_dict() if tok_a else {},
        "morph_b": tok_b.morph.to_dict() if tok_b else {},
    }
    return base


def _serialize_dep_click(
    base: dict[str, Any],
    exercise: DependencyClickExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    base["display"] = {
        "tokens": presentation["tokens"],
        "prompt_index": presentation["prompt_index"],
        "relation": presentation["relation"],
        "instruction": presentation.get("instruction", ""),
    }
    if exercise._near:
        base["display"]["near_feedback"] = presentation.get("near_feedback", "")
        base["near_indices"] = list(exercise._near)
    base["correct_index"] = exercise._answer_idx
    if exercise._also:
        base["correct_indices"] = exercise.correct_indices
    base["correct_answer"] = exercise.answer_form
    prompt = exercise._doc[exercise._prompt_idx] if exercise._doc is not None else None
    base["metadata"] = {
        "deprel": presentation["relation"],
        "prompt_lemma": getattr(prompt, "lemma_", "") if prompt is not None else "",
        "prompt_pos": getattr(prompt, "pos_", "") if prompt is not None else "",
    }
    return base


def _serialize_who_is_who(
    base: dict[str, Any],
    exercise: WhoIsWhoExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    options = presentation["options"]
    target = exercise.target
    base["display"] = {
        "sentence": presentation["sentence"],
        "options": options,
        "instruction": presentation.get("instruction", ""),
        "hint": presentation.get("hint", ""),
    }
    base["correct_answer"] = target
    base["correct_index"] = options.index(target) if target in options else -1
    base["metadata"] = {
        "ent_type": presentation.get("ent_type", ""),
        "lemma": exercise._lemmas.get(target.lower(), ""),
        "kb_description": presentation.get("hint", ""),
        "span": list(exercise._span),
    }
    return base


def _serialize_odd_one_out(
    base: dict[str, Any],
    exercise: OddOneOutExercise,
    presentation: dict[str, Any],
) -> dict[str, Any]:
    options = presentation["options"]
    base["display"] = {
        "options": options,
        "instruction": presentation.get("instruction", ""),
    }
    base["correct_answer"] = exercise._odd
    base["correct_index"] = options.index(exercise._odd) if exercise._odd in options else -1
    base["metadata"] = {"anchor": exercise._anchor, "sims": dict(exercise._sims)}
    return base


# -- Bank generation -----------------------------------------------------------


def generate_bank(
    nlp: Any,
    sentences: list[Any],
    vocab_data: Any,
    output_path: str,
    count_per_type: int = 50,
) -> dict[str, Any]:
    """Generate an exercise bank and write it to a JSON file.

    Args:
        nlp: Loaded spaCy model.
        sentences: List of sentence objects with .text attribute.
        vocab_data: VocabularyData instance.
        output_path: Path to write the JSON bank file.
        count_per_type: Number of exercises to attempt per type.

    Returns:
        The bank dict that was written.

    Note:
        Shares the dispatch engine (``generate_exercises_from_sentences``) and
        serializer (``serialize_exercises``) with the plaintext path, so the
        type registry lives in exactly one place. The corpus path differs only
        in shuffling its (typically large) sentence pool.
    """
    from latincy_learn.generation import generate_exercises_from_sentences

    sentence_texts = [getattr(s, "text", str(s)) for s in sentences]
    exercises = generate_exercises_from_sentences(
        sentence_texts,
        nlp=nlp,
        vocab_data=vocab_data,
        count_per_type=count_per_type,
        shuffle=True,
    )
    serialized = serialize_exercises(exercises)

    bank: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exercise_count": len(serialized),
        "exercises": serialized,
    }

    Path(output_path).write_text(
        json.dumps(bank, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return bank


# -- Plaintext -> bank ---------------------------------------------------------

# Bank id prefix per exercise class, kept consistent with generate_bank()'s
# prefixes. Derived from the class (not present()) so we never call present()
# twice — some exercises shuffle/seed state on presentation.
_BANK_PREFIX: dict[str, str] = {
    "ClozeExercise": "mc_cloze",
    "FreeResponseClozeExercise": "free_response",
    "SemanticPairClozeExercise": "semantic_pair",
    "FreeTranslationExercise": "free_translation",
    "ColumnMatchExercise": "column_match",
    "MatchMadnessExercise": "match_madness",
    "MorphParseExercise": "morph_parse",
    "DoubleClozeExercise": "double_cloze",
    "DependencyClickExercise": "dep_click",
    "WhoIsWhoExercise": "who_is_who",
    "OddOneOutExercise": "odd_one_out",
}


def bank_type(exercise: Exercise) -> str:
    """The bank type name / id prefix of an exercise (``mc_cloze``, ``wh_question``)."""
    return getattr(type(exercise), "TYPE_NAME", None) or _BANK_PREFIX.get(
        type(exercise).__name__, "exercise"
    )


# Fields drawn at random for a card (wrong options), as opposed to the ones
# its text fixes. A stem leaves them out.
_DRAWN = ("options", "options_a", "options_b", "choices", "distractors")
_NOT_HASHED = ("id", "stem", "metadata", "components")


def content_id(item: dict[str, Any], prefix: str | None = None) -> str:
    """A card's id from what the learner sees and is graded on: ``<type>_<8 hex>``.

    Hashes every field but ``id``, ``stem``, ``metadata`` and ``components``,
    so a rebuild keeps the id of an unchanged card (and the log rows and
    reports that name it), and a card whose question or answer changed gets a
    new one. Options and tiles are shuffled at generation, so list order and
    the positions into lists (``*_index``, ``*_indices``) do not count: two
    cards that differ only there share a base id and are told apart by suffix.
    """
    return _digest({k: v for k, v in item.items() if k not in _NOT_HASHED}, prefix or item.get("type"))


def stem_id(item: dict[str, Any], prefix: str | None = None) -> str:
    """The exercise a card draws, whatever was drawn for it: ``<type>_<8 hex>``.

    As :func:`content_id`, but without the fields drawn at random (wrong
    options: ``options``, ``options_a``, ``options_b``, ``choices``,
    ``distractors``). Two cards that ask the same thing of the same text with
    other options share a stem; a stem is not unique within a bank.
    """
    fixed = {k: v for k, v in item.items() if k not in _NOT_HASHED + _DRAWN}
    if isinstance(fixed.get("display"), dict):
        fixed["display"] = {k: v for k, v in fixed["display"].items() if k not in _DRAWN}
    return _digest(fixed, prefix or item.get("type"))


def _digest(fields: dict[str, Any], prefix: Any) -> str:
    digest = hashlib.sha1(json.dumps(_canonical(fields), sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()
    return f"{prefix or 'item'}_{digest[:8]}"


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()
                if not (k.endswith("_index") or k.endswith("_indices"))}
    if isinstance(value, (list, tuple)):
        items = [_canonical(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False, default=str))
    return value


def serialize_exercises(exercises: list[Exercise]) -> list[dict[str, Any]]:
    """Serialize a list of prepared exercises with content-derived, typed ids.

    Ids come from :func:`content_id`; identical cards get ``-2``, ``-3``…
    in bank order. Each item also carries its :func:`stem_id` (``stem``) and
    the keys it exercises (``components``), which is what tracking and
    scheduling work on.
    """
    serialized: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for exercise in exercises:
        item = serialize_exercise(exercise, "")
        base = content_id(item, bank_type(exercise))
        seen[base] = seen.get(base, 0) + 1
        item["id"] = base if seen[base] == 1 else f"{base}-{seen[base]}"
        item["stem"] = stem_id(item, bank_type(exercise))
        serialized.append(item)
    return stamp(serialized)


def bank_from_text(
    text: str,
    *,
    nlp: Any,
    vocab_data: Any = None,
    types: list[str] | None = None,
    count_per_type: int = 5,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
    output_path: str | None = None,
    kb: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an exercise bank from *any* plaintext Latin input.

    Closes the loop on the ``plaintext -> exercises`` abstraction: this is the
    producer-side path that turns raw text into the frozen JSON bank the API
    serves (no NLP at request time). Delegates exercise creation to
    :func:`latincy_learn.generation.generate_exercises`, then serializes.

    Args:
        text: Raw Latin plaintext (one or more sentences).
        nlp: Loaded spaCy/LatinCy model.
        vocab_data: Optional enrichment (distractors/glosses). Not required.
        types: Exercise type names to attempt; defaults to all plaintext types.
        count_per_type: Target exercises per type.
        lexicon: Optional explicit form->lemma map for vocab drills (e.g. adapted
            from a latincy-vocab list built on this same text via
            :func:`latincy_learn.data.vocab_list.lexicon_from_vocab_list`).
        output_path: If given, write the bank JSON here.

    Returns:
        The bank dict (also written to ``output_path`` when provided).
    """
    from latincy_learn.generation import generate_exercises

    exercises = generate_exercises(
        text,
        nlp=nlp,
        vocab_data=vocab_data,
        types=types,
        count_per_type=count_per_type,
        lexicon=lexicon,
        glosses=glosses,
        kb=kb,
    )
    serialized = serialize_exercises(exercises)
    bank: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exercise_count": len(serialized),
        "exercises": serialized,
    }
    if output_path:
        Path(output_path).write_text(
            json.dumps(bank, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return bank


# -- CLI entry point -----------------------------------------------------------


def _cli_generate_bank(argv: list[str] | None = None) -> None:
    """CLI entry point for latincy-learn-generate-bank."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="latincy-learn-generate-bank",
        description="Generate an exercise bank JSON file.",
    )
    parser.add_argument(
        "--output", "-o",
        default="exercise_bank.json",
        help="Output file path (default: exercise_bank.json)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="Exercises per type to generate (default: 50)",
    )
    parser.add_argument(
        "--model",
        default="la_core_web_lg",
        help="spaCy model name (default: la_core_web_lg)",
    )
    parser.add_argument(
        "--source",
        choices=["treebank", "primers", "both", "text"],
        default="treebank",
        help="Sentence source (default: treebank). Use 'text' with --input "
             "to build a bank from any plaintext Latin file. 'treebank' and "
             "'primers' read local files (--ud-dir, --primers-dir); none ship "
             "with the package.",
    )
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="Plaintext Latin file to build exercises from (with --source text). "
             "Use '-' to read from stdin.",
    )
    parser.add_argument(
        "--treebank",
        default="perseus",
        help="Treebank name (default: perseus)",
    )
    parser.add_argument("--words-dir", default=None, help="Override vocabulary data directory")
    parser.add_argument("--ud-dir", default=None, help="Override UD treebanks directory")
    parser.add_argument("--primers-dir", default=None, help="Override primers directory")
    parser.add_argument("--level", choices=["beginner", "intermediate"], default=None)
    parser.add_argument("--max-chapter", type=int, default=None)

    args = parser.parse_args(argv)

    from latincy_learn._model import MODEL_HINT, require_spacy

    spacy = require_spacy()

    from latincy_learn.data.treebank import load_treebank_sentences
    from latincy_learn.data.vocabulary import VocabularyData

    # Read the inputs before the model loads: a missing file or directory
    # should cost a message, not a model load and a traceback.
    text = ""
    if args.source == "text":
        if not args.input:
            print("Error: --source text requires --input FILE (or '-').", file=sys.stderr)
            sys.exit(1)
        try:
            text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            print(f"Error: cannot read {args.input}: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
            sys.exit(1)
        if not text.strip():
            print("Error: input text is empty.", file=sys.stderr)
            sys.exit(1)
    sentences: list[Any] = []
    try:
        if args.source in ("treebank", "both"):
            print(f"Loading treebank sentences ({args.treebank})...")
            sentences.extend(load_treebank_sentences(
                treebank=args.treebank, ud_dir=args.ud_dir,
            ))
        if args.source in ("primers", "both"):
            from latincy_learn.data.primers import load_primer_sentences

            print("Loading primer sentences...")
            sentences.extend(load_primer_sentences(
                primers_dir=args.primers_dir,
                level=args.level,
                max_chapter=args.max_chapter,
            ))
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Pass --ud-dir / --primers-dir, or use --source text --input FILE.", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:   # an unknown --treebank name, or a corpus file that does not parse
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if args.source != "text" and not sentences:
        print("Error: No sentences loaded.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading model: {args.model}...")
    try:
        nlp = spacy.load(args.model)
    except OSError:
        print(f"Error: spaCy model '{args.model}' not found.", file=sys.stderr)
        print(MODEL_HINT, file=sys.stderr)
        sys.exit(1)

    # --- Plaintext path: any Latin text -> bank ---
    if args.source == "text":
        vocab_data = VocabularyData(words_dir=args.words_dir)
        print(f"Generating up to {args.count} exercises per type from plaintext...")
        bank = bank_from_text(
            text,
            nlp=nlp,
            vocab_data=vocab_data,
            count_per_type=args.count,
            output_path=args.output,
        )
        print(f"Wrote {bank['exercise_count']} exercises to {args.output}")
        return

    print(f"Loaded {len(sentences)} sentences.")

    vocab_data = VocabularyData(words_dir=args.words_dir)

    print(f"Generating {args.count} exercises per type...")
    bank = generate_bank(
        nlp=nlp,
        sentences=sentences,
        vocab_data=vocab_data,
        output_path=args.output,
        count_per_type=args.count,
    )

    print(f"Wrote {bank['exercise_count']} exercises to {args.output}")


# -- Bank preview --------------------------------------------------------------


def preview_bank(bank_path: str) -> None:
    """Print a human-readable preview of an exercise bank."""
    from collections import Counter

    data = json.loads(Path(bank_path).read_text(encoding="utf-8"))

    exercises = data["exercises"]
    print(f"Exercise Bank — {len(exercises)} exercises")
    print(f"Generated: {data.get('generated_at', 'unknown')}")

    # Summary by type
    type_counts = Counter(ex["type"] for ex in exercises)
    print("\nBy type:")
    for t, c in sorted(type_counts.items()):
        print(f"  {t}: {c}")
    print()

    for ex in exercises:
        _print_exercise(ex)
        print()


def _print_exercise(ex: dict[str, Any]) -> None:
    """Print a single exercise in readable format."""
    print(f"--- [{ex['id']}] {ex['type']} ---")
    display = ex.get("display", {})

    if ex["type"] in (
        "cloze_mc",
        "free_response_cloze",
        "free_translation",
        "semantic_pair_cloze",
        "double_cloze",
        "who_is_who",
    ):
        print(f"  {display.get('sentence', '')}")
        if display.get("hint"):
            print(f"  Hint: {display['hint']}")

    if ex["type"] == "dep_click":
        words = [
            f"[{w}]" if i == display.get("prompt_index") else w
            for i, w in enumerate(display.get("tokens", []))
        ]
        print(f"  {' '.join(words)}")
        print(f"  {display.get('instruction', '')}")
        print(f"  Answer: {ex.get('correct_answer', '?')} (#{ex.get('correct_index')})")

    if "options" in display:
        for i, opt in enumerate(display["options"]):
            marker = "*" if opt == ex.get("correct_answer") else " "
            print(f"  {marker} {chr(65 + i)}) {opt}")

    if "options_a" in display:
        print("  Blank A:", ", ".join(display["options_a"]))
        print("  Blank B:", ", ".join(display["options_b"]))
        print(f"  Correct: {ex.get('correct_answer_a')} | {ex.get('correct_answer_b')}")

    if "l2_column" in display:
        l2 = display["l2_column"]
        l1 = display.get("l1_column", [])
        for form, trans in zip(l2, l1):
            print(f"  {form:>15s}  →  {trans}")
        if "pairs" in ex:
            correct = {p["form"]: p["lemma"] for p in ex["pairs"]}
            print(f"  Correct: {correct}")

    if ex["type"] in ("cloze_mc", "free_response_cloze"):
        print(f"  Answer: {ex.get('correct_answer', '?')}")

    if ex["type"] == "free_translation":
        print(f"  Answer: {ex.get('correct_answer', '?')}")
        print(f"  Glosses: {display.get('glosses', [])}")


def _cli_preview_bank(argv: list[str] | None = None) -> None:
    """CLI entry point for latincy-learn-preview-bank."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="latincy-learn-preview-bank",
        description="Preview an exercise bank in human-readable format.",
    )
    parser.add_argument("bank_file", help="Path to exercise_bank.json")
    args = parser.parse_args(argv)

    preview_bank(args.bank_file)


if __name__ == "__main__":
    _cli_generate_bank()
