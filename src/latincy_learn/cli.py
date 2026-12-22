"""NLP-driven interactive CLI quiz runner for latincy-learn.

Loads a LatinCy spaCy model, draws sentences from a plaintext file or a
latincy-readers corpus, and generates exercises dynamically using NLP analysis.

Usage:
    latincy-learn                              # 10 mixed questions (default)
    latincy-learn --mode cloze --count 5       # 5 MC cloze (UD Perseus, via latincy-readers)
    latincy-learn --mode free --count 3        # 3 free-response cloze
    latincy-learn --mode vocab --count 5       # 5 word-matching drills
    latincy-learn --input passage.txt          # sentences from any plaintext Latin
    latincy-learn --reader proiel              # or another latincy-readers corpus
    latincy-learn --log session.jsonl          # export interaction log
"""
from __future__ import annotations

import argparse
import random
import sys
from typing import Any

from latincy_learn.data.parallel import load_parallel_sentences
from latincy_learn.data.corpus import split_sentences
from latincy_learn.data.readers import add_reader_arguments, reader_sentences, resolve_reader_options
from latincy_learn.data.vocabulary import VocabularyData
from latincy_learn.generation import (
    make_cloze_exercise,
    make_free_response_exercise,
    make_match_madness_exercise,
    make_semantic_pair_exercise,
    make_tile_assembly_exercise,
    make_translation_exercise,
    make_translation_match_exercise,
    make_vocab_exercise,
    ensure_whitakers,
    passage_glosses,
    passage_lexicon,
    passage_pool,
    PassageGlosses,
)
from latincy_learn.logging.logger import InteractionLogger

# -- ANSI color helpers -------------------------------------------------------

GREEN = "\033[32m"
RED = "\033[31m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def _green(text: str) -> str:
    return f"{GREEN}{text}{RESET}"


def _red(text: str) -> str:
    return f"{RED}{text}{RESET}"


def _bold(text: str) -> str:
    return f"{BOLD}{text}{RESET}"


def _dim(text: str) -> str:
    return f"{DIM}{text}{RESET}"


# -- Quiz question runners ----------------------------------------------------

_MAX_ATTEMPTS = 10  # Retry limit when no suitable cloze target found
_VOCAB_WINDOW = 12  # consecutive corpus sentences one vocabulary drill reads
_POOL_SENTENCES = 40  # sentences read for the blank types' option pool


def option_pool(nlp: Any, sentences: list[Any], k: int = _POOL_SENTENCES) -> list[dict[str, Any]]:
    """The blank types' wrong options for a corpus quiz: the inflected words
    of ``k`` sentences drawn from it (``generation.passage_pool``), so a
    blank is offered real forms in its own paradigm cell."""
    if nlp is None or not sentences:
        return []
    drawn = random.sample(list(sentences), min(k, len(sentences)))
    return passage_pool(nlp, [getattr(s, "text", str(s)) for s in drawn])


def run_cloze_question(
    nlp: Any,
    sentences: list[Any],
    vocab_data: VocabularyData | None,
    logger: InteractionLogger | None,
    pool: list[dict[str, Any]] | None = None,
) -> bool | None:
    """Present one NLP-generated MC cloze question. Returns True/False/None.
    ``pool``: wrong options to draw on (:func:`option_pool`); without it,
    frequent words of ``vocab_data``."""
    for _ in range(_MAX_ATTEMPTS):
        sentence = random.choice(sentences)
        exercise = make_cloze_exercise(nlp, sentence.text, vocab_data, passage_tokens=pool or None)
        if exercise is not None:
            break
    else:
        return None  # No suitable sentence found

    presentation = exercise.present()
    options = presentation["options"]
    labels = "ABCD"[: len(options)]

    print(f"\n  {presentation['sentence']}\n")
    for i, opt in enumerate(options):
        print(f"    {labels[i]}) {opt}")
    print()

    answer_letter = _get_choice(labels)
    chosen = options[labels.index(answer_letter)]

    result = exercise.evaluate(chosen)
    fb = exercise.feedback()

    if logger:
        record = exercise.run(chosen)
        logger.log(record)

    if result.correct:
        print(f"  {_green('Correct!')}")
        return True
    else:
        print(f"  {_red('Incorrect.')} The answer is {_bold(result.expected)}.")
        if fb.get("error_type"):
            print(f"  {_dim(fb['error_type'])}")
        return False


def run_free_question(
    nlp: Any,
    sentences: list[Any],
    vocab_data: VocabularyData | None,
    logger: InteractionLogger | None,
) -> bool | None:
    """Present one NLP-generated free-response cloze. Returns True/False/None."""
    for _ in range(_MAX_ATTEMPTS):
        sentence = random.choice(sentences)
        exercise = make_free_response_exercise(nlp, sentence.text, vocab_data)
        if exercise is not None:
            break
    else:
        return None

    presentation = exercise.present()
    sentence = presentation["sentence"]
    cue = (presentation.get("cue") or {}).get("text")
    if cue:
        sentence = sentence.replace("______", f"______ ({cue})", 1)
    print(f"\n  {sentence}\n")

    answer = input(f"  {_dim('Your answer:')} ").strip()

    result = exercise.evaluate(answer)
    fb = exercise.feedback()

    if logger:
        record = exercise.run(answer)
        logger.log(record)

    if result.correct:
        print(f"  {_green('Correct!')}")
        return True
    else:
        print(f"  {_red('Incorrect.')} The answer is {_bold(result.expected)}.")
        hint = fb.get("hint")
        if hint:
            print(f"  {_dim(hint)}")
        return False


def _passage_vocab_exercise(
    make: Any,
    vocab_data: VocabularyData | None,
    nlp: Any,
    sentences: list[Any] | None,
) -> Any:
    """A vocabulary drill on the words of a stretch of the corpus.

    Latin -> English from latincy-lexicon's glosses where its pipe is on the
    model, else form -> lemma (the passage's stem-changing pairs). With no
    passage to read, or none that yields a drill, the word-list form -> lemma
    table when ``--words-dir`` gave one; else None.
    """
    if nlp is not None and sentences:
        parsed: dict[str, Any] = {}

        def parse(text: str) -> Any:   # glosses and lexicon read the same docs
            if text not in parsed:
                parsed[text] = nlp(text)
            return parsed[text]

        for _ in range(_MAX_ATTEMPTS):
            start = random.randrange(max(1, len(sentences) - _VOCAB_WINDOW + 1))
            text = [s.text for s in sentences[start:start + _VOCAB_WINDOW]]
            glosses = passage_glosses(parse, text)
            lexicon = passage_lexicon(parse, text)
            if glosses or lexicon:
                # No word list here: a passage drill must not fill up with
                # off-passage entries (the word list is the fallback below).
                exercise = make(None, nlp=nlp, lexicon=lexicon, glosses=glosses)
                if exercise is not None:
                    return exercise
    if vocab_data is not None and vocab_data.has_lookups:
        return make(vocab_data, nlp=nlp)
    return None


def run_vocab_question(
    vocab_data: VocabularyData,
    nlp: Any = None,
    logger: InteractionLogger | None = None,
    sentences: list[Any] | None = None,
) -> bool | None:
    """Present one matching question. Returns True/False/None (no drill)."""
    exercise = _passage_vocab_exercise(make_vocab_exercise, vocab_data, nlp, sentences)
    if exercise is None:
        return None
    presentation = exercise.present()

    l2_col = presentation["l2_column"]
    l1_col = presentation["l1_column"]
    labels = "1234"[: len(l1_col)]

    print(f"\n  {_bold(presentation['instruction'])}\n")
    for i, form in enumerate(l2_col):
        print(f"    {chr(65 + i)}. {form}")
    print()
    for i, lemma in enumerate(l1_col):
        print(f"    {labels[i]}) {lemma}")
    print()

    # Collect answers: for each form, ask which lemma number
    pairs: list[str] = []
    for i, form in enumerate(l2_col):
        choice = _get_choice(labels)
        chosen_lemma = l1_col[labels.index(choice)]
        pairs.append(f"{form}:{chosen_lemma}")

    answer_str = ",".join(pairs)
    result = exercise.evaluate(answer_str)

    if logger:
        record = exercise.run(answer_str)
        logger.log(record)

    if result.correct:
        print(f"  {_green('All matched correctly!')}")
        return True
    else:
        detail = result.detail
        cc = detail["correct_count"]
        tot = detail["total"]
        print(f"  {_red(f'You got {cc}/{tot} correct.')}")
        fb = exercise.feedback()
        if "correct_pairs" in fb:
            print(f"  {_dim('Correct pairs:')}")
            for form, lemma in fb["correct_pairs"].items():
                print(f"    {form} → {lemma}")
        return False


def run_match_madness_question(
    vocab_data: VocabularyData,
    nlp: Any = None,
    logger: InteractionLogger | None = None,
    sentences: list[Any] | None = None,
) -> bool | None:
    """Present one timed matching question. Returns True/False/None (no drill)."""
    exercise = _passage_vocab_exercise(make_match_madness_exercise, vocab_data, nlp, sentences)
    if exercise is None:
        return None
    presentation = exercise.present()

    l2_col = presentation["l2_column"]
    l1_col = presentation["l1_column"]
    labels = "1234"[: len(l1_col)]

    tl = presentation["time_limit"]
    print(f"\n  {_bold('Match Madness!')} {_dim(f'({tl:.0f}s)')}")
    print(f"  {presentation['instruction']}\n")
    for i, form in enumerate(l2_col):
        print(f"    {chr(65 + i)}. {form}")
    print()
    for i, lemma in enumerate(l1_col):
        print(f"    {labels[i]}) {lemma}")
    print()

    pairs: list[str] = []
    for i, form in enumerate(l2_col):
        choice = _get_choice(labels)
        chosen_lemma = l1_col[labels.index(choice)]
        pairs.append(f"{form}:{chosen_lemma}")

    answer_str = ",".join(pairs)
    result = exercise.evaluate(answer_str)

    if logger:
        record = exercise.run(answer_str)
        logger.log(record)

    detail = result.detail
    if result.correct:
        elapsed = detail["elapsed"]
        score = detail["score"]
        print(f"  {_green(f'All correct in {elapsed:.1f}s!')} Score: {score:.2f}")
        return True
    else:
        parts = []
        if detail["correct_count"] < detail["total"]:
            parts.append(f"You got {detail['correct_count']}/{detail['total']} correct.")
        if detail["over_time"]:
            parts.append(f"Over time! ({detail['elapsed']:.1f}s / {detail['time_limit']:.0f}s)")
        print(f"  {_red(' '.join(parts))}")
        fb = exercise.feedback()
        if "correct_pairs" in fb:
            print(f"  {_dim('Correct pairs:')}")
            for form, lemma in fb["correct_pairs"].items():
                print(f"    {form} → {lemma}")
        return False


def run_pair_question(
    nlp: Any,
    sentences: list[Any],
    vocab_data: VocabularyData,
    logger: InteractionLogger | None,
    pool: list[dict[str, Any]] | None = None,
) -> bool | None:
    """Present one collocation-pair cloze question. Returns True/False/None.
    ``pool``: wrong options to draw on (:func:`option_pool`)."""
    for _ in range(_MAX_ATTEMPTS):
        sentence = random.choice(sentences)
        exercise = make_semantic_pair_exercise(nlp, sentence.text, vocab_data, passage_tokens=pool or None)
        if exercise is not None:
            break
    else:
        return None

    presentation = exercise.present()
    options_a = presentation["options_a"]
    options_b = presentation["options_b"]
    labels_a = "ABCD"[: len(options_a)]
    labels_b = "ABCD"[: len(options_b)]

    print(f"\n  {presentation['sentence']}\n")
    print(f"  {_bold('Blank A:')}")
    for i, opt in enumerate(options_a):
        print(f"    {labels_a[i]}) {opt}")
    print()

    answer_a_letter = _get_choice(labels_a)
    chosen_a = options_a[labels_a.index(answer_a_letter)]

    print(f"  {_bold('Blank B:')}")
    for i, opt in enumerate(options_b):
        print(f"    {labels_b[i]}) {opt}")
    print()

    answer_b_letter = _get_choice(labels_b)
    chosen_b = options_b[labels_b.index(answer_b_letter)]

    answer_str = f"{chosen_a}|{chosen_b}"
    result = exercise.evaluate(answer_str)
    fb = exercise.feedback()

    if logger:
        record = exercise.run(answer_str)
        logger.log(record)

    if result.correct:
        print(f"  {_green('Correct!')} These words are strong collocates.")
        return True
    else:
        print(f"  {_red('Incorrect.')} Expected: {_bold(result.expected.replace('|', ' and '))}")
        return False


def run_translation_question(
    nlp: Any,
    sentences: list[Any],
    vocab_data: VocabularyData,
    logger: InteractionLogger | None,
) -> bool | None:
    """Present one gloss→Latin free-translation question. Returns True/False/None."""
    for _ in range(_MAX_ATTEMPTS):
        sentence = random.choice(sentences)
        # An empty PassageGlosses: every passage word takes its own lexicon gloss.
        exercise = make_translation_exercise(nlp, sentence.text, vocab_data,
                                             passage_glosses=PassageGlosses())
        if exercise is not None:
            break
    else:
        return None

    presentation = exercise.present()
    print(f"\n  {presentation['sentence']}\n")

    answer = input(f"  {_dim('Type the Latin word:')} ").strip()

    result = exercise.evaluate(answer)
    fb = exercise.feedback()

    if logger:
        record = exercise.run(answer)
        logger.log(record)

    if result.correct:
        print(f"  {_green('Correct!')}")
        return True
    else:
        print(f"  {_red('Incorrect.')} The answer is {_bold(result.expected)}.")
        hint = fb.get("hint")
        if hint:
            print(f"  {_dim(hint)}")
        return False


def run_tile_question(
    nlp: Any,
    parallel_sentences: list[Any],
    logger: InteractionLogger | None,
) -> bool | None:
    """Present one tile-assembly question. Returns True/False/None."""
    for _ in range(_MAX_ATTEMPTS):
        sentence = random.choice(parallel_sentences)
        en = sentence.metadata.get("en", "")
        if not en:
            continue
        exercise = make_tile_assembly_exercise(nlp, sentence.text, en, mode="l1")
        if exercise is not None:
            break
    else:
        return None

    presentation = exercise.present()
    print(f"\n  {_bold('Latin:')} {presentation['prompt']}\n")
    print(f"  {_dim('Tiles:')} {' | '.join(presentation['tiles'])}\n")

    answer = input(f"  {_dim('Arrange the words:')} ").strip()

    result = exercise.evaluate(answer)

    if logger:
        record = exercise.run(answer)
        logger.log(record)

    if result.correct:
        print(f"  {_green('Correct!')}")
        return True
    else:
        fb = exercise.feedback()
        detail = result.detail
        pos = detail["positions_correct"]
        tot = detail["total_positions"]
        print(f"  {_red('Incorrect.')} {pos}/{tot} words in position.")
        print(f"  {_dim(fb['message'])}")
        return False


def run_comprehension_question(
    parallel_sentences: list[Any],
    logger: InteractionLogger | None,
) -> bool | None:
    """Present one translation-match MC question. Returns True/False/None."""
    exercise = make_translation_match_exercise(parallel_sentences)
    if exercise is None:
        return None

    presentation = exercise.present()
    options = presentation["options"]
    labels = "ABCD"[: len(options)]

    print(f"\n  {presentation['sentence']}\n")
    for i, opt in enumerate(options):
        print(f"    {labels[i]}) {opt}")
    print()

    answer_letter = _get_choice(labels)
    chosen = options[labels.index(answer_letter)]

    result = exercise.evaluate(chosen)

    if logger:
        record = exercise.run(chosen)
        logger.log(record)

    if result.correct:
        print(f"  {_green('Correct!')}")
        return True
    else:
        fb = exercise.feedback()
        print(f"  {_red('Incorrect.')} {_dim(fb['message'])}")
        return False


# -- Helpers -------------------------------------------------------------------


def _get_choice(valid: str) -> str:
    """Prompt until user enters a valid letter/number choice."""
    while True:
        raw = input(f"  {_dim('Your answer (' + '/'.join(valid) + '):')} ").strip().upper()
        if raw in valid:
            return raw
        print(f"  Please enter one of: {', '.join(valid)}")


def _print_score(correct: int, total: int) -> None:
    """Print running score line."""
    pct = (correct / total * 100) if total > 0 else 0
    color = GREEN if pct >= 70 else RED
    print(f"  {_dim('Score:')} {color}{correct}/{total} ({pct:.0f}%){RESET}")


def _load_spacy_model(model_name: str) -> Any:
    """Load a spaCy model with a clear error message on failure."""
    from latincy_learn._model import MODEL_HINT, require_spacy

    spacy = require_spacy()
    try:
        return spacy.load(model_name)
    except OSError:
        print(f"\n  {_red('Error:')} spaCy model '{model_name}' not found.")
        print("  " + MODEL_HINT.replace("\n", "\n  ") + "\n")
        sys.exit(1)


# -- Main entry point ---------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for latincy-learn."""
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in[:1] == ["generate"]:        # latincy-learn generate -t FILE -e TYPE -n N
        from latincy_learn.quiz import main as generate_main

        generate_main(args_in[1:])
        return
    parser = argparse.ArgumentParser(
        prog="latincy-learn",
        description="NLP-driven interactive Latin quiz — cloze, free response, and vocabulary.",
        epilog="A quiz of one exercise type from a text: latincy-learn generate -h",
    )
    parser.add_argument(
        "--mode",
        choices=["vocab", "cloze", "free", "match", "pair", "translate",
                 "tile", "comprehension", "mixed"],
        # pair needs --words-dir: kept, unlisted until its data is public (PJB 2026-12-17).
        metavar="{vocab,cloze,free,match,translate,tile,comprehension,mixed}",
        default="mixed",
        help="Quiz mode (default: mixed)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of questions (default: 10)",
    )
    parser.add_argument(
        "--model",
        default="la_core_web_lg",
        help="spaCy model name (default: la_core_web_lg)",
    )
    parser.add_argument(
        "--input", "-i",
        metavar="FILE",
        default=None,
        help="Plaintext Latin file to draw sentences from (in place of --reader)",
    )
    add_reader_arguments(parser)
    parser.add_argument(
        "--log",
        metavar="FILE",
        default=None,
        help="Export interaction log as JSONL",
    )
    parser.add_argument(
        "--words-dir",
        default=None,
        help=argparse.SUPPRESS,   # hidden until the word-list data is public (PJB 2026-12-17)
    )
    parser.add_argument(
        "--parallel-dir",
        default=None,
        help="Parallel corpus directory (JSONL with la/en/source); required for tile/comprehension",
    )
    args = parser.parse_args(argv)
    resolve_reader_options(parser, args)

    mode: str = args.mode
    count: int = args.count

    # Modes that require the spaCy model
    _NLP_MODES = {"vocab", "cloze", "free", "match", "pair", "translate", "mixed"}

    # -- Startup: load sentences, model, vocabulary --
    print(f"\n{_bold('latincy-learn')} — {mode} mode, {count} questions")
    print(_dim("  Loading data..."))

    # Load parallel sentences (needed for tile/comprehension modes)
    parallel_sentences = []
    if mode in ("tile", "comprehension", "mixed"):
        try:
            if args.parallel_dir is None:
                raise FileNotFoundError("no parallel corpus given")
            parallel_sentences = load_parallel_sentences(
                parallel_dir=args.parallel_dir,
                max_tokens=15,
            )
            print(
                f"  {_dim(f'Loaded {len(parallel_sentences)} parallel sentence pairs.')}"
            )
        except FileNotFoundError as e:
            if mode in ("tile", "comprehension"):
                print(f"\n  {_red('Error:')} {e}")
                print(f"  {_dim('No parallel corpus ships with the package: pass --parallel-dir DIR.')}")
                sys.exit(1)
            # For mixed mode, just skip parallel exercises

    # Sentences for the model modes: a plaintext file, or a latincy-readers corpus.
    sentences = []
    if mode in _NLP_MODES:
        try:
            if args.input:
                from pathlib import Path

                sentences = split_sentences(Path(args.input).read_text(encoding="utf-8-sig"),
                                            source=args.input)
                where = args.input
            else:
                sentences = reader_sentences(args)
                where = f"the {args.reader} corpus"
        except (ImportError, ValueError, OSError, UnicodeDecodeError) as e:
            print(f"\n  {_red('Error:')} {e}")
            sys.exit(1)
        if not sentences:
            print(f"\n  {_red('Error:')} no sentences of 4 to 25 words in {where}.")
            sys.exit(1)
        print(f"  {_dim(f'Loaded {len(sentences)} sentences from {where}.')}")

    # Initialize vocabulary data
    vocab_data = VocabularyData(words_dir=args.words_dir)

    # The model loads last: a missing data directory should not cost a model load.
    nlp = None
    if mode in _NLP_MODES:
        print(_dim("  Loading NLP model..."))
        nlp = _load_spacy_model(args.model)
        ensure_whitakers(nlp)   # glosses for translate and free cues, when latincy-lexicon is installed

    # Initialize logger
    logger = InteractionLogger()

    # The blank types' wrong options: forms from the corpus, read once.
    pool = option_pool(nlp, sentences) if mode in ("cloze", "pair", "mixed") else []

    print(_dim("  Type Ctrl-C to quit at any time.\n"))

    # -- Build question sequence --
    if mode == "mixed":
        # Not ``pool``: that name holds the blank types' wrong options.
        kinds = ["cloze", "free", "translate", "vocab", "match"]
        if vocab_data.collocations:
            kinds.append("pair")
        if parallel_sentences:
            kinds.extend(["tile", "comprehension"])
        question_types = [random.choice(kinds) for _ in range(count)]
    else:
        question_types = [mode] * count

    correct = 0
    asked = 0

    try:
        for i, qtype in enumerate(question_types, 1):
            print(f"\n{_bold(f'Question {i}/{count}')}")

            if qtype == "vocab":
                result = run_vocab_question(vocab_data, nlp=nlp, logger=logger, sentences=sentences)
            elif qtype == "cloze":
                result = run_cloze_question(nlp, sentences, vocab_data, logger, pool)
            elif qtype == "match":
                result = run_match_madness_question(vocab_data, nlp=nlp, logger=logger, sentences=sentences)
            elif qtype == "pair":
                result = run_pair_question(nlp, sentences, vocab_data, logger, pool)
            elif qtype == "translate":
                result = run_translation_question(nlp, sentences, vocab_data, logger)
            elif qtype == "tile":
                result = run_tile_question(nlp, parallel_sentences, logger)
            elif qtype == "comprehension":
                result = run_comprehension_question(parallel_sentences, logger)
            else:  # free
                result = run_free_question(nlp, sentences, vocab_data, logger)

            if result is None:
                print(f"  {_dim('Could not generate a question — skipping.')}")
                continue

            asked += 1
            if result:
                correct += 1
            _print_score(correct, asked)

    except (KeyboardInterrupt, EOFError):
        print(f"\n\n  {_dim('Quiz ended early.')}")

    # -- Final summary --
    if asked > 0:
        pct = correct / asked * 100
        color = GREEN if pct >= 70 else RED
        print(f"\n{_bold('Final Score')}")
        print(f"  {color}{correct}/{asked} ({pct:.0f}%){RESET}")
        if pct == 100:
            print(f"  {_green('Perfect score!')}")
        elif pct >= 80:
            print(f"  {_green('Great work!')}")
        elif pct >= 60:
            print(f"  Not bad — keep practicing!")
        else:
            print(f"  Keep at it — practice makes perfect!")

        # Error distribution from logger
        stats = logger.stats
        if stats["error_distribution"]:
            print(f"\n  {_bold('Error Analysis:')}")
            for err_type, err_count in stats["error_distribution"].items():
                print(f"    {err_type}: {err_count}")

    # -- Export log if requested --
    if args.log and logger.records:
        logger.export_jsonl(args.log)
        print(f"\n  {_dim(f'Session log exported to {args.log}')}")

    print()


if __name__ == "__main__":
    main()
