"""A quiz of one exercise type from one passage: ``latincy-learn generate``.

The bank builders make at most one card per sentence and type. A quiz wants
the opposite cut: one type, as many different items as the passage holds.
:func:`systematic` draws from every sentence over several rounds, keeps each
card once (by its ``stem``: what is asked, whatever options were drawn) and
orders the result so that different lemmas come before a second card on a
lemma already used.

Output: a bank (JSON, the shape the drill engine reads), a plain listing, or
a Markdown worksheet with the answer key at the end.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from latincy_learn.dynamics.components import components

#: Short names accepted by ``-e`` besides the type names themselves.
ALIASES: dict[str, str] = {
    "prinparts": "principal_parts", "pp": "principal_parts", "ppx": "principal_parts_extended",
    "cloze": "mc_cloze", "parse": "morph_parse", "decline": "decline_typed",
    "whq": "wh_question", "tiles": "sentence_tiles", "match": "column_match",
    "translate": "free_translation", "case": "case_function", "endings": "ending_cloze",
}

_PUNCT_AFTER = frozenset(",.;:?!)")

# Tenses by their traditional names, as the drill engine shows them (its TENSE map).
_TENSE = {"Pres": "present", "Imp": "imperfect", "Fut": "future", "Past": "perfect",
          "Pqp": "pluperfect", "FutPerf": "future perfect"}


def _shown(feature: str, value: Any) -> str:
    if feature != "Tense":
        return str(value)
    return " → ".join(_TENSE.get(part.strip(), part.strip()) for part in str(value).split("→"))


def type_names() -> tuple[str, ...]:
    from latincy_learn.generation import ALL_TYPES

    return tuple(ALL_TYPES)


def resolve_type(name: str) -> str:
    """The exercise type ``name`` means: a type name, an alias, or a unique prefix."""
    names = type_names()
    key = name.strip().lower().replace("-", "_")
    if key in names:
        return key
    if key in ALIASES:
        return ALIASES[key]
    hits = [n for n in names if n.startswith(key)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"unknown exercise type {name!r}; one of: {', '.join(names)}")


def with_choices(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cards whose answer is typed by default (``principal_parts``) as multiple choice:
    the options they keep in their metadata are shown.

    The card is another question now, so it gets its own id (as
    :func:`~latincy_learn.bank.content_id` promises); its ``stem`` stays, since
    the options are drawn.
    """
    from latincy_learn.bank import content_id

    out = []
    for item in items:
        options = (item.get("metadata") or {}).get("options")
        if options and not (item.get("display") or {}).get("options"):
            item = {**item, "display": {**(item.get("display") or {}), "options": list(options)}}
            if item.get("id"):
                old = str(item["id"])
                base, dash, n = old.rpartition("-")
                suffix = f"-{n}" if dash and n.isdigit() else ""
                prefix = (base if suffix else old).rpartition("_")[0] or item.get("type")
                item["id"] = content_id(item, prefix) + suffix
        out.append(item)
    return out


def variety_key(item: dict[str, Any]) -> str:
    """What makes two cards "the same item" for a quiz: the lemma, else the form, else the stem."""
    keys = components(item)
    for prefix in ("lemma:", "form:"):
        for k in keys:
            if k.startswith(prefix):
                return k
    return str(item.get("stem") or item.get("id"))


def systematic(
    doc: Any,
    type_name: str,
    n: int,
    *,
    vocab_data: Any = None,
    kb: dict[str, dict[str, Any]] | None = None,
    seed: Any = None,
    max_rounds: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Up to ``n`` different cards of one type from an analyzed passage.

    Returns ``(items, info)``; ``info`` has ``found`` (cards the passage gave),
    ``keys`` (different lemmas or forms among them) and ``skipped`` (the layer
    report when the type cannot be made from this doc).
    """
    from latincy_learn.docs import exercises_from_doc
    from latincy_learn.generation import _PASSAGE_FACTORIES

    if seed is not None:
        random.seed(seed)
    try:
        n_sentences = sum(1 for _ in doc.sents)
    except Exception:
        n_sentences = n
    per_round = n if type_name in _PASSAGE_FACTORIES else max(n_sentences, 1)

    by_stem: dict[str, dict[str, Any]] = {}
    skipped: dict[str, Any] = {}
    quiet = 0
    for _ in range(max_rounds):
        drills = exercises_from_doc(doc, types=[type_name], count_per_type=per_round,
                                    vocab_data=vocab_data, kb=kb)
        skipped = dict(drills.skipped)
        if skipped:
            break
        before = len(by_stem)
        for item in drills.to_dicts():
            by_stem.setdefault(str(item.get("stem") or item["id"]), item)
        quiet = quiet + 1 if len(by_stem) == before else 0
        if quiet >= 3 or len({variety_key(i) for i in by_stem.values()}) >= n:
            break

    # One card per lemma first, then second cards, in the order they turned up.
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in by_stem.values():
        groups.setdefault(variety_key(item), []).append(item)
    ordered: list[dict[str, Any]] = []
    depth = 0
    while len(ordered) < len(by_stem):
        ordered.extend(g[depth] for g in groups.values() if len(g) > depth)
        depth += 1
    items = ordered[:n]
    return items, {"found": len(by_stem), "keys": len(groups), "skipped": skipped}


# -- rendering ------------------------------------------------------------------


def _join(tokens: list[str], glue: Any = ()) -> str:
    """Tokens as running text: punctuation and the ``glue`` indices (split
    enclitics, ``display.glue``) attached to the token before them."""
    attached = set(glue or ())
    out = ""
    for i, tok in enumerate(tokens):
        out += tok if (not out or tok in _PUNCT_AFTER or i in attached) else " " + tok
    return out


def _grid(display: dict[str, Any], cells: dict[str, str]) -> list[str]:
    rows, cols = display.get("rows") or [], display.get("cols") or []
    rf, cf = str(display.get("row_feature", "")), str(display.get("col_feature", ""))
    lines = ["| | " + " | ".join(_shown(cf, c) for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for r in rows:
        lines.append(f"| {_shown(rf, r)} | " + " | ".join(cells.get(f"{r}|{c}", "") for c in cols) + " |")
    return lines


def render(item: dict[str, Any]) -> tuple[list[str], list[str]]:
    """``(question lines, answer lines)`` for one card, as plain text."""
    d = item.get("display") or {}
    q: list[str] = []
    tokens = list(d.get("tokens") or [])
    if tokens and d.get("prompt_index") is not None:
        i = int(d["prompt_index"])
        tokens[i] = f"[{tokens[i]}]"
    elif tokens and d.get("target_index") is not None and "entry" not in d:
        i = int(d["target_index"])
        if item.get("type") == "relative_pronoun":
            tokens[i] = "_____"
        elif "___" not in tokens[i]:
            tokens[i] = f"[{tokens[i]}]" + (f" ({d['lemma']})" if d.get("lemma") else "")

    if "mode" in d:                                   # paradigm grids
        fixed = ", ".join(f"{k} {_shown(k, v)}" for k, v in (d.get("fixed") or {}).items())
        q.append(str(d.get("lemma", "")) + (f" ({fixed})" if fixed else ""))
        answers = item.get("answer_cells") or {}
        q.extend(_grid(d, {c: answers.get(c, "") for c in d.get("attested") or []}))
        if d.get("chips"):
            q.append(" / ".join(d["chips"]))
        # Other spellings a typed grid accepts (accepted_cells), after the cell's form.
        also = item.get("accepted_cells") or {}
        key = {c: " / ".join([f, *also.get(c, [])]) for c, f in answers.items()}
        return q, _grid(d, key)
    if "l2_column" in d:                              # matching
        left, right = d["l2_column"], d.get("l1_column") or []
        q.append("   ".join(f"{chr(65 + i)}. {w}" for i, w in enumerate(left)))
        q.extend(f"{i + 1}) {w}" for i, w in enumerate(right))
        key = {p["form"]: p["lemma"] for p in item.get("pairs") or []}
        return q, [f"{w} = {key.get(w, '?')}" for w in left]

    if d.get("entry"):
        q.append(str(d["entry"]))
    elif d.get("sentence"):
        sentence = str(d["sentence"])
        cue = d.get("cue") if isinstance(d.get("cue"), dict) else {}
        if cue.get("text") and "______" in sentence:      # free_response: lemma or gloss beside the blank
            sentence = sentence.replace("______", f"______ ({cue['text']})", 1)
        q.append(sentence)
    elif tokens and "tiles" not in d:
        q.append(_join(tokens, d.get("glue")))
    if d.get("question"):
        q.append(str(d["question"]))
    if d.get("form"):
        q.append(f"{d['form']}: " + ", ".join(d.get("features") or []))
    elif isinstance(d.get("features"), dict):
        q.append(", ".join(f"{k}: {_shown(k, v)}" for k, v in d["features"].items()))
    if d.get("glosses"):
        q.append("; ".join(str(g) for g in d["glosses"][:3]))
    if d.get("tiles"):
        q.append(" / ".join(d["tiles"]))
    if isinstance(d.get("options"), list):
        q.append("   ".join(f"{chr(97 + i)}) {o}" for i, o in enumerate(d["options"])))
    for label in ("a", "b"):
        if d.get(f"options_{label}"):
            q.append(f"{label.upper()}: " + ", ".join(d[f"options_{label}"]))
    return q, [str(item.get("correct_answer", ""))]


def _instructions(items: list[dict[str, Any]]) -> tuple[str, bool]:
    """The cards' instruction, and whether it is the same on every card (then it is said once)."""
    said = [str((i.get("display") or {}).get("instruction") or "") for i in items]
    shared = len(set(said)) <= 1
    return (said[0] if said and shared else ""), shared


def _question(item: dict[str, Any], shared: bool) -> tuple[list[str], list[str]]:
    question, answer = render(item)
    own = str((item.get("display") or {}).get("instruction") or "")
    if not shared and own:           # dep_click, morph_parse: the instruction is the question
        question = question[:1] + [own] + question[1:]
    return question, answer


def as_text(items: list[dict[str, Any]], title: str) -> str:
    instruction, shared = _instructions(items)
    lines = [title, *([instruction] if instruction else []), ""]
    for i, item in enumerate(items, 1):
        question, answer = _question(item, shared)
        lines.append(f"{i:>2}. {question[0] if question else ''}")
        lines.extend(f"    {x}" for x in question[1:])
        lines.extend(f"    = {x}" for x in answer)
        lines.append("")                  # a blank line between items
    return "\n".join(lines)


def as_markdown(items: list[dict[str, Any]], title: str) -> str:
    """A worksheet: the questions, then the answer key."""
    instruction, shared = _instructions(items)
    lines = [f"# {title}", ""]
    if instruction:
        lines += [instruction, ""]
    key: list[str] = []
    for i, item in enumerate(items, 1):
        question, answer = _question(item, shared)
        table = any(x.startswith("|") for x in question)
        lines.append(f"{i}. {question[0] if question else ''}")
        if table:
            lines += ["", *question[1:], ""]
        else:
            lines.extend(f"   - {x}" for x in question[1:])
        if any(x.startswith("|") for x in answer):
            key += [f"{i}.", "", *answer, ""]
        else:
            key.append(f"{i}. " + "; ".join(answer))
    return "\n".join(lines + ["", "## Answer key", "", *key]) + "\n"


# -- CLI ------------------------------------------------------------------------


def _list_types() -> str:
    from latincy_learn.generation import required_layers

    alias_of: dict[str, list[str]] = {}
    for alias, name in ALIASES.items():
        alias_of.setdefault(name, []).append(alias)
    rows = []
    for name in type_names():
        layers = ", ".join(sorted(required_layers(name))) or "-"
        rows.append(f"  {name:<20} {', '.join(alias_of.get(name, [])):<18} {layers}")
    return "type                 aliases            needs\n" + "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    """``latincy-learn generate -t FILE -e TYPE [-n N] [-o OUT]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="latincy-learn generate",
        description="A quiz of one exercise type from one passage: up to N different items.",
    )
    parser.add_argument("-t", "--text", metavar="FILE", help="Latin text (.txt or .txtd); '-' reads stdin")
    parser.add_argument("-e", "--exercise", metavar="TYPE", required=True,
                        help="Exercise type, alias or unique prefix (e.g. prinparts); 'list' shows them")
    parser.add_argument("-n", "--count", type=int, default=10, help="Items wanted (default: 10)")
    parser.add_argument("-o", "--output", metavar="OUT", default=None,
                        help="OUT.json: a bank for the drill engine; OUT.md: a worksheet with an answer "
                             "key; without -o: a listing with answers on stdout")
    parser.add_argument("--seed", default=None, help="Seed, for the same quiz again")
    parser.add_argument("--choices", action="store_true",
                        help="Show options for types whose answer is typed by default (principal_parts)")
    parser.add_argument("--model", default="la_core_web_lg", help="spaCy model (default: la_core_web_lg)")
    # Hidden until the word-list data it reads is public (PJB 2026-12-17).
    parser.add_argument("--words-dir", default=None, metavar="DIR", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    def fail(message: str, hint: str = "") -> None:
        print(f"Error: {message}", file=sys.stderr)
        if hint:
            print(hint, file=sys.stderr)
        sys.exit(1)

    if args.exercise.strip().lower() == "list":
        print(_list_types())
        return
    try:
        type_name = resolve_type(args.exercise)
    except ValueError as e:
        fail(str(e))
    if args.count < 1:
        fail("-n must be at least 1.")
    suffix = Path(args.output).suffix.lower() if args.output else ""
    if args.output and suffix not in (".json", ".md"):
        fail(f"-o {args.output}: the file name must end in .json or .md.")
    if not args.text:
        fail("-t FILE is required.")

    # Read the text before the model loads: a mistyped path should cost a message.
    try:
        if args.text == "-":
            text, source = sys.stdin.read(), "stdin"
        else:
            from latincy_learn.data.txtd import read_text_file

            _, text = read_text_file(Path(args.text))
            source = Path(args.text).name
    except (OSError, UnicodeDecodeError) as e:
        fail(f"cannot read {args.text}: {getattr(e, 'strerror', None) or e}")
    if not text.strip():
        fail("the text is empty.")

    from latincy_learn._model import MODEL_HINT, require_spacy
    from latincy_learn.generation import ensure_whitakers

    spacy = require_spacy()
    try:
        nlp = spacy.load(args.model)
    except OSError:
        fail(f"spaCy model '{args.model}' not found.", MODEL_HINT)
    ensure_whitakers(nlp)

    vocab_data = None
    if args.words_dir:
        from latincy_learn.data.vocabulary import VocabularyData

        vocab_data = VocabularyData(words_dir=args.words_dir)

    items, info = systematic(nlp(text), type_name, args.count, vocab_data=vocab_data, seed=args.seed)
    if info["skipped"]:
        why = info["skipped"].get(type_name, {})
        fail(f"{type_name} needs: {', '.join(why.get('missing', []))}.", str(why.get("install") or ""))
    if not items:
        fail(f"no {type_name} items could be made from {source}.")

    if args.choices:
        items = with_choices(items)
    title = f"{type_name}: {source}"
    if suffix == ".json":
        bank = {"generated_at": datetime.now(timezone.utc).isoformat(),
                "exercise_count": len(items), "exercises": items}
        Path(args.output).write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    elif suffix == ".md":
        Path(args.output).write_text(as_markdown(items, title), encoding="utf-8")
    else:
        print(as_text(items, title), end="")
    note = f"{len(items)} {type_name} items from {source} ({len({variety_key(i) for i in items})} different words)"
    if len(items) < args.count:
        note += f"; {args.count} were asked for, and the passage gives {info['found']}"
    print((f"Wrote {args.output}: " if args.output else "") + note, file=sys.stderr)
