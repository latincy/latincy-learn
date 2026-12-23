"""The exercise catalog: every type built, next, or blocked — as data.

One row per exercise type the package implements *or* that the textbook
survey (``.claude/reports/2026-10-28-textbook-exercise-types.md``) found
and the package does not yet implement. Built rows read their layers from
the exercise class (``REQUIRED_LAYERS``), so the catalog cannot drift from
the code; ``next`` / ``blocked`` rows name what they would need.

Statuses:
- ``built``   — generated and rendered; ``layers`` are its requirements
- ``next``    — buildable from resources the package already has
- ``blocked`` — needs a resource that does not exist yet (``needs``)

CLI: ``latincy-learn-catalog`` (``--json`` for machine output).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

FAMILIES = ("vocabulary", "morphology", "syntax", "semantics", "entities", "reading", "production")


@dataclass(frozen=True)
class Entry:
    name: str
    family: str
    status: str                      # built | next | blocked
    sources: tuple[str, ...] = ()    # textbook locators the type is modeled on
    layers: tuple[str, ...] = ()     # required layers (built: from the class)
    needs: tuple[str, ...] = ()      # next / blocked: what is missing
    renders: bool = True             # built: the drill engine has a card for it


@dataclass(frozen=True)
class Work:
    """A textbook the locators in ``Entry.sources`` point into."""
    key: str                               # the short name every locator starts with
    authors: tuple[tuple[str, str], ...]   # (family, given)
    title: str
    year: int
    place: str
    publisher: str
    site: str                              # where the edition below is hosted
    url: str                               # the edition the locators were checked against
    edition: str = ""


#: Textbooks cited, in bibliography order. Section and page locators follow these
#: editions; README.md and CITATION.cff carry the same list (tests check both).
WORKS: tuple[Work, ...] = (
    Work("Initium", (("Appleton", "R. B."), ("Jones", "W. H. S.")),
         "Initium: A First Latin Course on the Direct Method", 1916,
         "Cambridge", "Cambridge University Press", "Latin Wikisource",
         "https://la.wikisource.org/wiki/Liber:Initium;_a_first_Latin_course_on_the_direct_method_"
         "%28IA_initiumfirstlati00appl%29.pdf"),
    Work("D'Ooge", (("D'Ooge", "Benjamin L."),),
         "Latin for Beginners", 1911,
         "Boston", "Ginn and Company", "English Wikisource",
         "https://en.wikisource.org/wiki/Latin_for_beginners_%281911%29"),
    Work("A New Latin Primer", (("Maxey", "Mima"), ("Fay", "Marjorie J.")),
         "A New Latin Primer", 1933,
         "Boston", "D. C. Heath and Company", "Latin Wikisource",
         "https://la.wikisource.org/wiki/A_New_Latin_Primer"),
    Work("Ora Maritima", (("Sonnenschein", "E. A."),),
         "Ora Maritima: A Latin Story for Beginners, with Grammar and Exercises", 1909,
         "London", "Swan Sonnenschein & Co.", "English Wikisource",
         "https://en.wikisource.org/wiki/Ora_Maritima", edition="6th ed."),
)


#: Research the repo's pedagogical support draws on (the schedulers in ``dynamics``
#: and the drill engine), in PJB's wording; the README carries the same list (tests check it).
BIBLIOGRAPHY: tuple[str, ...] = (
    "Leitner, S. 1972. So lernt man lernen: der Weg zum Erfolg. Freiburg.",
    "Woźniak, P., and Gorzelańczyk, E. 1994. \u201cOptimization of Repetition Spacing in the Practice of Learning.\u201d "
    "Acta Neurobiologiae Experimentalis 54 (1) (March 31): 59\u201362. https://pubmed.ncbi.nlm.nih.gov/8023714/.",
)


def work_for(locator: str) -> Work | None:
    """The work a source locator points into, by its leading short name."""
    return next((w for w in WORKS if locator.startswith(w.key)), None)


def cite(work: Work) -> str:
    """One Markdown bibliography line."""
    (family, given), *rest = work.authors
    names = f"{family}, {given}" + "".join(f", and {g} {f}" for f, g in rest)
    edition = f" {work.edition}" if work.edition else ""
    return (f"- {names.rstrip('.')}. *{work.title}*.{edition} {work.place}: "
            f"{work.publisher}, {work.year}. [{work.site}]({work.url}).")


def _built(name: str, family: str, *sources: str, renders: bool = True) -> Entry:
    from latincy_learn.generation import required_layers

    return Entry(name, family, "built", tuple(sources), tuple(sorted(required_layers(name))),
                 renders=renders)


def entries() -> list[Entry]:
    """The full catalog, built types first, then next, then blocked."""
    rows = [
        # -- built -----------------------------------------------------------
        _built("mc_cloze", "morphology", "D'Ooge passim (sentence completion)"),
        _built("free_response", "morphology", "Initium §III 'Adde vocabulum omissum'"),
        _built("double_cloze", "morphology", "Ora Maritima Preparations p. 60 (compare forms)"),
        _built("morph_parse", "morphology", "D'Ooge §34 'give the number and case, and the use'"),
        _built("form_production", "morphology", "Initium §XIV 'Adde verba'"),
        _built("transform", "morphology", "Initium §§VIII–XVII 'Verte …'", "Ora Maritima p. 124", "D'Ooge §§26, 30"),
        _built("ending_cloze", "morphology", "Initium §§I, II, IV, VI, VIII 'Adde partes vocabulorum omissas'"),
        _built("principal_parts", "morphology", "D'Ooge §§367, 515"),
        _built("principal_parts_extended", "morphology", "D'Ooge §§367, 515"),
        _built("paradigm_sort", "morphology", "D'Ooge §§505, 520 (fill out the summary)"),
        _built("decline_typed", "morphology", "D'Ooge §§59–94 'Decline'"),
        _built("synopsis", "morphology", "D'Ooge §198"),
        _built("dep_click", "syntax", "D'Ooge §47 (point out the objects, the genitive of the possessor)"),
        _built("wh_question", "syntax", "Initium §I EXERCITATIO", "Ora Maritima pp. 102 ff. 'Conversation'", "D'Ooge §40"),
        _built("case_function", "syntax", "D'Ooge §§34, 43a, 47, 50a"),
        _built("word_order", "syntax", "D'Ooge §§69, 118"),
        _built("column_match", "vocabulary", "D'Ooge §§26, 502–503 (give the Latin / the English)"),
        _built("match_madness", "vocabulary", "D'Ooge §§502–503 (timed)"),
        _built("free_translation", "vocabulary", "D'Ooge passim (L→E)"),
        _built("odd_one_out", "semantics"),
        _built("semantic_pair", "semantics"),
        _built("who_is_who", "entities"),
        Entry("memory_mode", "reading", "built", ("Initium §II 'sine libris respondete'",),
              (), ("engine option: wh_question / dep_click from memory (nav site: m)",)),
        _built("recall", "production", "A New Latin Primer, Authors' Foreword (dictation, imitation)"),
        _built("relative_pronoun", "syntax", "Initium §III 'Verte et eum … in relativa'"),
        _built("relative_rewrite", "syntax", "Initium §III 'Verte et eum … in relativa'"),
        _built("participle_rewrite", "syntax", "D'Ooge §378"),
        _built("sentence_tiles", "reading", "Initium §II 'sine libris respondete'",
               "A New Latin Primer, Authors' Foreword (imitation)"),
        _built("collocation_pair", "semantics"),
        # Hidden until the macronizer is on PyPI (PJB 2026-12-11); the code path still works.
        Entry("macronized_display", "reading", "blocked", (), (),
              ("a macronizer on PyPI (display option: latincy-build-site --macrons / "
               "bank_from_substrate(macrons=True))",)),
        # -- next: buildable now -------------------------------------------------
        # -- blocked: resource missing -------------------------------------------
        Entry("tile_assembly", "syntax", "blocked", ("Ora Maritima p. 101 (re-translation)",), ("parallel",),
              ("aligned English for the input text (sentence_tiles is the Latin-only half)",)),
        Entry("retranslation", "production", "blocked",
              ("Ora Maritima p. 101 (Contents: 'English sentences for re-translation')", "D'Ooge passim (E→L)"),
              ("parallel",), ("aligned English for the input text",)),
        Entry("dictation", "production", "blocked", ("A New Latin Primer, Dictation Lessons",), (),
              ("text-to-speech (not yet available)",)),
        Entry("free_writing", "production", "blocked",
              ("A New Latin Primer, Topics for Free Writing", "Ora Maritima p. 117"), ("syntax", "morph"),
              ("live model endpoint to parse learner Latin", "learner-error classifier")),
        Entry("sentence_combining", "production", "blocked", ("Initium §III 'Coniunge has binas sententias'",),
              ("syntax", "morph"), ("live model endpoint to parse learner Latin",)),
        Entry("english_derivatives", "vocabulary", "blocked", ("D'Ooge vocabularies",), (),
              ("Latin -> English derivative dataset",)),
        Entry("picture_prompt", "reading", "blocked", ("D'Ooge §62", "Initium §XI 'Specta tabulam pictam'"),
              ("entity",), ("entity linking -> licensed images",)),
        Entry("animacy_questions", "syntax", "blocked", ("Initium §I EXERCITATIO",), ("syntax", "morph"),
              ("animacy lexicon: wh_question skips masc./fem. things today",)),
        Entry("ablative_uses", "syntax", "blocked", ("D'Ooge §50a",), ("syntax", "morph"),
              ("ablative-use classifier: UD files means/manner/time/separation as obl",)),
        Entry("comprehension_inferential", "reading", "blocked", (), (),
              ("discourse-level QA beyond the literal (wh_question covers who/whom/to whom)",)),
    ]
    return rows


#: What the learner does, per built row: the README table's middle column and,
#: through :func:`instruction`, the line on the card itself.
DOES: dict[str, str] = {
    "mc_cloze": "one word blanked; choose from options",
    "free_response": "type the missing word",
    "double_cloze": "two blanks on a grammatical contrast (case, tense); choose each",
    "morph_parse": "give a word's case, number, etc.",
    "form_production": "lemma given; type the form the sentence needs",
    "transform": "choose the form or sentence after one feature changes",
    "ending_cloze": "choose the ending that makes the adjective agree",
    "principal_parts": "fill the blanked slot of a dictionary entry",
    "principal_parts_extended": "fill the blanked slot of a dictionary entry",
    "paradigm_sort": "place each form in its cell of the grid",
    "decline_typed": "type the declension; attested cells are given",
    "synopsis": "one person and number through every tense, active and passive",
    "dep_click": "click the word related to a prompt word (subject, object, possessor…)",
    "wh_question": "a generated Latin question; click the answer in the sentence",
    "case_function": "choose the function of the highlighted word",
    "word_order": "click the word in an emphatic position",
    "relative_pronoun": "pick the pronoun that agrees with its antecedent and role",
    "relative_rewrite": 'rewrite "… et is …" as one sentence with a relative clause',
    "participle_rewrite": "choose the participle that replaces a relative clause",
    "column_match": "match Latin words to meanings (form to lemma when there are no glosses)",
    "match_madness": "the same, timed; scored on speed and accuracy",
    "free_translation": "one word shown as its English gloss; type the Latin form",
    "odd_one_out": "four options; one does not belong",
    "semantic_pair": "two blanks whose words often co-occur",
    "collocation_pair": "fill both words of a marked collocation",
    "who_is_who": "a name is gapped; choose among the passage's names",
    "sentence_tiles": "rebuild a just-read sentence in the author's order",
    "recall": "reproduce a sentence after a timed look",
    "memory_mode": "answer `wh_question` and `dep_click` from memory",
}

#: Rows that are display options, not exercise types.
DISPLAY_OPTIONS: tuple[str, ...] = ("memory_mode", "macronized_display")  # macronized_display hidden (blocked) until the macronizer is on PyPI

def instruction(name: str) -> str:
    """A card's instruction: the type's ``DOES`` line, as a sentence.

    The README table and the card read the same line, so the wording is
    written once.
    """
    text = DOES[name]
    return text[0].upper() + text[1:] + "."


#: What each required layer is (the README's key to the layers column).
LAYERS: tuple[tuple[str, str], ...] = (
    ("`lemma`, `morph`, `syntax`, `entity`",
     "the model's lemmas, morphology, dependency parse and named entities"),
    ("`gloss`", "English glosses from latincy-lexicon"),
    ("`lexicon`", "latincy-lexicon is installed (inflection and principal parts)"),
    ("`vectors`", "the model has word vectors"),
    ("`ppmi`", "collocation statistics were supplied"),
    ("`collocation`", "the input marks collocations"),
)

#: The install extras: (name, packages, entry points that need it). The exercise
#: types and layers that need an extra are read from the catalog, not listed here.
EXTRAS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("model", ("spacy",), ("ExercisePipeline", "latincy-learn", "latincy-learn-generate-bank", "latincy-build-site")),
    ("lexicon", ("latincy-lexicon",), ()),
    ("readers", ("latincy-readers",), ("latincy-learn", "latincy-learn-generate-bank")),
)

_README_GROUPS: tuple[tuple[str, ...], ...] = (
    ("morphology",), ("syntax",), ("vocabulary",), ("semantics", "entities", "reading", "production"),
)


def short_locator(locator: str) -> str:
    """A source locator without its quoted rubric or parenthetical gloss."""
    return re.sub(r"\s(?:'[^']*'|\([^)]*\))$", "", locator)


def readme_block() -> str:
    """The README's exercise-types tables, as Markdown."""
    built = [e for e in entries() if e.status == "built"]

    def modeled(e: Entry) -> str:
        return "; ".join(dict.fromkeys(short_locator(s) for s in e.sources)) or "—"

    out: list[str] = []
    for families in _README_GROUPS:
        rows = [e for e in built if e.family in families and e.name not in DISPLAY_OPTIONS]
        mixed = len(families) > 1
        out += [f"**{', '.join(families).capitalize()} ({len(rows)})**", "",
                "| type |" + (" family |" if mixed else "") + " what the learner does | required layers | modeled on |",
                "|---|" + ("---|" if mixed else "") + "---|---|---|"]
        out += [f"| `{e.name}` |" + (f" {e.family} |" if mixed else "")
                + f" {DOES[e.name]} | {', '.join(e.layers) or '—'} | {modeled(e)} |" for e in rows]
        out.append("")
    options = [e for e in built if e.name in DISPLAY_OPTIONS]
    out += [f"**Display options ({len(options)})**", "", "| option | what it does | modeled on |", "|---|---|---|"]
    out += [f"| `{e.name}` | {DOES[e.name]} | {modeled(e)} |" for e in options]
    out += ["", "**Layers**", "", "| layer | meaning |", "|---|---|"]
    out += [f"| {name} | {meaning} |" for name, meaning in LAYERS]
    return "\n".join(out)


def extras_block() -> str:
    """The README's table of install extras, as Markdown."""
    built = [e for e in entries() if e.status == "built"]
    out = ["| extra | installs | needed for |", "|---|---|---|"]
    for name, packages, uses in EXTRAS:
        needed = [f"`{u}`" for u in uses] + [f"`{e.name}`" for e in built if name in e.layers]
        cell = ", ".join(needed)
        if name == "lexicon":
            cell += "; the `gloss` layer"
        if name == "readers":
            cell += ": sentences from a corpus (`--reader`; not needed with `--input FILE`)"
        out.append(f"| `[{name}]` | {', '.join(packages)} | {cell} |")
    return "\n".join(out)


def as_dicts() -> list[dict[str, Any]]:
    return [asdict(e) for e in entries()]


def summary() -> dict[str, dict[str, int]]:
    """``{family: {status: count}}``."""
    out: dict[str, dict[str, int]] = {f: {"built": 0, "next": 0, "blocked": 0} for f in FAMILIES}
    for e in entries():
        out.setdefault(e.family, {"built": 0, "next": 0, "blocked": 0})[e.status] += 1
    return out


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="latincy-learn-catalog",
                                     description="List exercise types: built, next, blocked.")
    parser.add_argument("--json", action="store_true", help="JSON output")
    parser.add_argument("--status", choices=["built", "next", "blocked"], default=None)
    parser.add_argument("--works", action="store_true", help="the textbooks cited, as Markdown")
    parser.add_argument("--bibliography", action="store_true", help="the select bibliography (research), as Markdown")
    parser.add_argument("--readme", action="store_true", help="the README's exercise-types tables, as Markdown")
    parser.add_argument("--extras", action="store_true", help="the README's table of install extras, as Markdown")
    args = parser.parse_args(argv)
    if args.extras:
        print(extras_block())
        return
    if args.readme:
        print(readme_block())
        return
    if args.bibliography:
        print("\n".join(f"- {ref}" for ref in BIBLIOGRAPHY))
        return
    if args.works:
        print("\n".join(cite(w) for w in WORKS))
        return
    rows = [e for e in entries() if args.status in (None, e.status)]
    if args.json:
        print(json.dumps([asdict(e) for e in rows], indent=2, ensure_ascii=False))
        return
    width = max(len(e.name) for e in rows)
    for status in ("built", "next", "blocked"):
        group = [e for e in rows if e.status == status]
        if not group:
            continue
        print(f"\n{status} ({len(group)})")
        for e in group:
            extra = ", ".join(e.layers) if status == "built" else "; ".join(e.needs)
            print(f"  {e.name:<{width}}  {e.family:<11}  {extra}")


if __name__ == "__main__":
    main()
