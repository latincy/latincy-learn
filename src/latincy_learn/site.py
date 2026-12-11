"""Static site generator (Tier 1): a directory of Latin texts -> a static drill site.

The teacher workflow: drop ``.txt``/``.txtd`` files in a folder, run::

    latincy-build-site ./texts ./site --model la_core_web_lg

and get plain HTML that runs on any static host (GitHub Pages, Netlify, a
shared folder). No server and no model are needed to *view* it: every exercise
bank is inlined and shuffles client-side, so re-drills feel endless.

Two layouts share one build:

- ``nav`` (default) — a single self-contained ``index.html``: sticky left nav
  listing every text and every exercise type, one page at a time, with a
  presentation mode for talks.
- ``pages`` — one drill page per text plus an index, with the engine as
  sibling assets.

This is the same produce-once engine as the API, with a third emission target:
static HTML instead of a live endpoint. Tier 2 (live "regenerate") can layer on
top later without touching any of this.
"""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from latincy_learn.bank import bank_from_text
from latincy_learn.data.kb import load_kb
from latincy_learn.data.txtd import iter_text_files, read_text_file
from latincy_learn.data.vocabulary import VocabularyData
from latincy_learn.generation import ensure_whitakers, passage_glosses

_TEMPLATES = Path(__file__).parent / "templates"

# Front-matter keys surfaced as page/index metadata, in display order.
_META_KEYS = ("work", "author", "genre", "date", "language", "source")

# Every type the drill engine renders and a plaintext build can produce.
# Most are click/tap; form_production and recall take typed answers.
# Types whose layers or resources a build lacks are skipped (see
# generation.available_types), so the list can be generous.
_SITE_TYPES = [
    "mc_cloze", "column_match", "morph_parse",
    "double_cloze", "dep_click", "who_is_who", "odd_one_out",
    "wh_question", "case_function", "word_order",
    "form_production", "transform", "ending_cloze", "principal_parts", "paradigm_sort",
    "recall", "relative_pronoun", "free_translation", "decline_typed", "synopsis",
    "relative_rewrite", "participle_rewrite", "sentence_tiles",
]


def _slugify(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return slug or "text"


def _title_for(meta: dict, fallback: str) -> str:
    return str(meta.get("work") or meta.get("title") or fallback)


def _meta_html(meta: dict) -> str:
    bits: list[str] = []
    author = meta.get("author")
    if author:
        bits.append(html.escape(str(author)))
    date = meta.get("date")
    if date not in (None, ""):
        bits.append(html.escape(str(date)))
    genre = meta.get("genre")
    if genre:
        bits.append(html.escape(str(genre)))
    src = meta.get("source")
    inner = " · ".join(bits)
    if src:
        inner += f' · <a href="{html.escape(str(src))}">source</a>' if inner else \
                 f'<a href="{html.escape(str(src))}">source</a>'
    return inner


def _index_row(entry: dict) -> str:
    meta = entry["meta"]
    badges = "".join(
        f'<span class="badge">{html.escape(str(meta[k]))}</span>'
        for k in _META_KEYS if meta.get(k) not in (None, "")
    )
    counts = entry["counts"]
    count_badge = (
        f'<span class="badge">{entry["total"]} exercises</span>'
        + "".join(f'<span class="badge">{html.escape(t)}: {n}</span>'
                  for t, n in sorted(counts.items()))
    )
    search = " ".join(
        str(v) for v in (entry["title"], *(meta.get(k, "") for k in _META_KEYS))
    ).lower()
    return (
        f'<a class="item" href="{entry["slug"]}.html" data-search="{html.escape(search)}">'
        f'<h2>{html.escape(entry["title"])}</h2>'
        f'<div class="sub">{_meta_html(meta) or "&nbsp;"}</div>'
        f'<div class="badges">{count_badge}{badges}</div>'
        f"</a>"
    )


def _build_banks(
    input_dir: str | Path,
    *,
    nlp: Any,
    count_per_type: int,
    types: list[str] | None,
    use_glosses: bool,
    kb: dict | None = None,
    macrons: bool = False,
    vocab_data: Any = None,
) -> list[dict]:
    """Analyze every text once; one entry (with its exercise bank) per text.

    The layout-independent half of the build: everything the writers below
    need is on the entry — ``slug``, ``title``, ``meta``, ``exercises``,
    ``counts``, ``total``, ``source_file``.
    """
    drill_types = types if types is not None else _SITE_TYPES
    if types is None and vocab_data is not None and vocab_data.collocations:
        drill_types = [*_SITE_TYPES, "semantic_pair"]   # needs collocation statistics
    glosses_on = ensure_whitakers(nlp) if use_glosses else False

    entries: list[dict] = []
    used_slugs: set[str] = set()

    for path in iter_text_files(input_dir):
        meta, text = read_text_file(path)
        if not text.strip():
            continue
        glosses = passage_glosses(nlp, text) if glosses_on else None
        bank = bank_from_text(
            text, nlp=nlp, types=drill_types, vocab_data=vocab_data,
            count_per_type=count_per_type, glosses=glosses, kb=kb,
        )
        exercises = bank["exercises"]
        if not exercises:
            continue
        if macrons:
            from latincy_learn.macrons import macronize_bank

            sents = [[t.text for t in s] for s in nlp(text).sents]
            exercises = macronize_bank(exercises, sents)

        slug = _slugify(path.stem)
        while slug in used_slugs:
            slug += "-x"
        used_slugs.add(slug)

        counts: dict[str, int] = {}
        for ex in exercises:
            counts[ex["type"]] = counts.get(ex["type"], 0) + 1

        entries.append({
            "slug": slug, "title": _title_for(meta, path.stem), "meta": meta,
            "exercises": exercises, "total": len(exercises), "counts": counts,
            "source_file": path.name, "text": text,
        })
    return entries


def _report_js(report_url: str | None) -> str:
    """A script that also POSTs each report row (JSON) to ``report_url``.

    Empty without a URL, so a default build makes no network calls. Only
    reports are sent, never attempts; the row is the engine's log row
    (``t, source, bank, id, type, report, text, v``). Sending is best effort:
    a failure leaves the report in the browser's log as before. The endpoint
    must accept a cross-origin ``application/json`` POST (CORS).
    """
    if not report_url:
        return ""
    url = json.dumps(report_url, ensure_ascii=False).replace("</", "<\\/")
    return (
        "<script>\n"
        "// Reports also go to the --report-url endpoint.\n"
        "window.LatincyDrills.onRecord(function (row) {\n"
        "  if (!row.report) return;\n"
        f"  fetch({url}, {{ method: \"POST\", headers: {{ \"Content-Type\": \"application/json\" }},\n"
        "                body: JSON.stringify(row), keepalive: true }).catch(function () {});\n"
        "});\n"
        "</script>"
    )


def _static_claim(networked: bool) -> str:
    """The footer's closing claim, only on a build that makes no network calls."""
    return "." if networked else " ·\n  static, no server, no tracking."


def _write_pages_site(out: Path, entries: list[dict], *, schedule: bool = True,
                      report_url: str | None = None) -> None:
    """``pages`` layout: one ``<slug>.html`` per text, ``index.html``, assets."""
    drill_tpl = (_TEMPLATES / "drill_template.html").read_text(encoding="utf-8")
    index_tpl = (_TEMPLATES / "index_template.html").read_text(encoding="utf-8")
    # Shared assets, copied alongside the pages (relative links, file://-safe):
    # page chrome (site.css) + the drill component engine and its styles,
    # which other hosts (e.g. latincy-viewer) also consume as package data.
    for asset in ("site.css", "drill.css", "drill_engine.js"):
        (out / asset).write_text(
            (_TEMPLATES / asset).read_text(encoding="utf-8"), encoding="utf-8"
        )
    for e in entries:
        page = (
            drill_tpl
            .replace("__TITLE__", html.escape(e["title"]))
            .replace("__META__", _meta_html(e["meta"]))
            .replace("__LATINCY_BANK_JSON__", json.dumps(e["exercises"], ensure_ascii=False))
            .replace("__SCHEDULE__", "true" if schedule else "false")
            .replace("__REPORT_JS__", _report_js(report_url))
            .replace("__STATIC_CLAIM__", _static_claim(bool(report_url)))
        )
        (out / f"{e['slug']}.html").write_text(page, encoding="utf-8")

    rows = "\n".join(_index_row(e) for e in entries) or "<p>No texts found.</p>"
    index = (
        index_tpl
        .replace("__COUNT__", str(len(entries)))
        .replace("__ROWS__", rows)
    )
    (out / "index.html").write_text(index, encoding="utf-8")


def _page_section(page_id: str, title: str, sub: str, *, type_name: str = "", regen: bool = False) -> str:
    """One hidden ``<section class="page">`` with the drill control bar + slot.

    Family pages carry ``data-type`` so the client labels them from the
    engine's TAG map (single-sourced) and drops the type filter.
    """
    attr = f' data-type="{html.escape(type_name)}"' if type_name else ""
    # Live sites (--api): a text page can ask the API for a fresh bank.
    regen_btn = ('        <button class="regen ghost" aria-label="regenerate drills">↻</button>\n'
                 if regen else "")
    return (
        f'    <section class="page" id="page-{html.escape(page_id)}"{attr} hidden>\n'
        f'      <h1>{html.escape(title)}</h1>\n'
        f'      <p class="page-meta">{sub or "&nbsp;"}</p>\n'
        f'      <div class="bar latincy-drills-bar">\n'
        f'        <button class="skip ghost">Skip →</button>\n'
        f'        <button class="report ghost">Report</button>\n'
        f'{regen_btn}'
        f'        <label class="visually-hidden">exercise type\n'
        f'          <select class="filter pill"><option value="">all types</option></select></label>\n'
        f'        <span class="progress"></span>\n'
        f'      </div>\n'
        f'      <div class="slot"></div>\n'
        f'    </section>'
    )


_SLOT = re.compile(r"<<PJB[^<>]*>>")


def _visible_slots(markup: str) -> str:
    """Render ``<<PJB: …>>`` prose slots visibly in built HTML.  (placeholder-ok)

    Raw, a slot parses as an unknown ``<pjb:>`` tag and vanishes from the
    page. Escaped, it shows; the raw slot is kept in an adjacent comment so
    ``check-placeholders.sh`` still finds it in the built output and blocks
    publishing until Patrick has filled it.
    """
    return _SLOT.sub(lambda m: f"{html.escape(m.group(0))}<!-- {m.group(0)} -->", markup)


# The "your text" page and the client code that talks to the API; only built
# into live sites (--api), so the static default makes no network calls.
_MINE_NAV = '    <a href="#mine" data-page="mine">your text</a>'
_MINE_PAGE = """    <section class="page" id="page-mine" hidden>
      <h1>your text</h1>
      <textarea class="answer mine-text" rows="6" spellcheck="false" lang="la"
        aria-label="Latin text"></textarea>
      <div class="bar latincy-drills-bar">
        <button class="gen act" aria-label="regenerate drills">↻</button>
        <button class="report ghost">Report</button>
        <span class="progress"></span>
        <span class="status"></span>
      </div>
      <div class="slot"></div>
    </section>"""
_API_JS = (_TEMPLATES / "site_api.js")


def _write_nav_site(
    out: Path,
    entries: list[dict],
    *,
    api: dict[str, Any] | None = None,
    schedule: bool = True,
    report_url: str | None = None,
) -> None:
    """``nav`` layout: one self-contained ``index.html`` for all texts.

    ``api`` (``{"url", "types", "count"}``) makes a live site: a ↻ button on
    each text page and a page for pasting new text, both calling the
    producer endpoint ``POST {url}/api/v1/banks/generate``.
    """
    # Slots in the template's own markup only — the inlined engine's slots
    # are JS strings, escaped at render time by the engine.
    tpl = _visible_slots((_TEMPLATES / "site_template.html").read_text(encoding="utf-8"))

    nav_texts: list[str] = []
    pages: list[str] = []
    for n, e in enumerate(entries, 1):
        pid = f"t-{e['slug']}"
        author = e["meta"].get("author")
        sub = f"{html.escape(str(author))} · " if author else ""
        nav_texts.append(
            f'    <a href="#{pid}" data-page="{pid}">{n} · {html.escape(e["title"])}'
            f'<small>{sub}{e["total"]} drills</small></a>'
        )
        pages.append(_page_section(pid, e["title"], _meta_html(e["meta"]), regen=bool(api)))

    family_counts: dict[str, int] = {}
    for e in entries:
        for t, c in e["counts"].items():
            family_counts[t] = family_counts.get(t, 0) + c
    nav_families: list[str] = []
    for t in sorted(family_counts):
        pid = f"f-{t}"
        nav_families.append(
            f'    <a href="#{pid}" data-page="{pid}" data-type="{html.escape(t)}">{html.escape(t)}'
            f'<small>{family_counts[t]} drills · {len([e for e in entries if t in e["counts"]])} texts</small></a>'
        )
        # Subtitle = the texts this type draws on (data, not prose).
        titles = " · ".join(html.escape(e["title"]) for e in entries if t in e["counts"])
        pages.append(_page_section(pid, t, titles, type_name=t))

    banks = {e["slug"]: e["exercises"] for e in entries}
    if api:
        nav_families.append(_visible_slots(_MINE_NAV))
        pages.append(_visible_slots(_MINE_PAGE))
        live = {**api, "texts": {e["slug"]: e.get("text", "") for e in entries}}
        api_js = ("window.__API__ = " + json.dumps(live, ensure_ascii=False).replace("</", "<\\/") + ";\n"
                  + _API_JS.read_text(encoding="utf-8"))
    else:
        api_js = ""
    page = (
        tpl
        .replace("__SITE_CSS__", (_TEMPLATES / "site.css").read_text(encoding="utf-8"))
        .replace("__DRILL_CSS__", (_TEMPLATES / "drill.css").read_text(encoding="utf-8"))
        .replace("__ENGINE_JS__", (_TEMPLATES / "drill_engine.js").read_text(encoding="utf-8"))
        .replace("__COUNT__", str(len(entries)))
        .replace("__NAV_TEXTS__", "\n".join(nav_texts))
        .replace("__NAV_FAMILIES__", "\n".join(nav_families))
        .replace("__PAGES__", "\n".join(pages) or "    <p>No texts found.</p>")
        .replace("__BANKS_JSON__", json.dumps(banks, ensure_ascii=False))
        .replace("__API_JS__", api_js)
        .replace("__SCHEDULE__", "true" if schedule else "false")
        .replace("__REPORT_JS__", _report_js(report_url))
        .replace("__STATIC_CLAIM__", _static_claim(bool(api or report_url)))
    )
    (out / "index.html").write_text(page, encoding="utf-8")


def build_site(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    nlp: Any,
    count_per_type: int = 8,
    types: list[str] | None = None,
    use_glosses: bool = True,
    layout: str = "nav",
    kb_path: str | Path | None = None,
    macrons: bool = False,
    api_url: str | None = None,
    schedule: bool = True,
    report_url: str | None = None,
    words_dir: str | Path | None = None,
) -> list[dict]:
    """Generate a static drill site from a directory of txt/txtd files.

    Returns the list of per-text entries (for logging/tests). ``layout`` is
    ``"nav"`` (one self-contained ``index.html``, the default) or ``"pages"``
    (one ``<slug>.html`` per text plus ``index.html`` and sibling assets).
    ``use_glosses`` adds latincy-lexicon's ``whitakers_words`` pipe (if
    installed) so vocab drills are real Latin->English. ``kb_path`` is an
    optional entity JSONL (latincy-kb shape) for who-is-who hints.
    ``macrons`` shows the drills' Latin macronized (needs latincy-macronizer;
    a no-op without it). ``api_url`` (nav layout) makes the site live: the
    banks stay pre-baked, and a ↻ button / a paste-your-text page ask the
    LatinCy Learn API there for fresh ones. ``schedule`` has the drill engine
    pick each round by what the learner has due and has not met (state kept
    in the browser; see :mod:`latincy_learn.dynamics`); off, rounds are random.
    ``report_url`` also POSTs each report the learner files to that URL as
    JSON (both layouts; the latincy-learn-site route is ``/api/v1/reports/``);
    without it reports stay in the browser's log. ``words_dir`` is a folder of
    latincy-words outputs (:class:`~latincy_learn.data.vocabulary.VocabularyData`):
    word frequencies weight which words are asked about, and collocation
    statistics (``latin-collocations.tsv``) add ``semantic_pair`` cards.
    """
    if layout not in ("nav", "pages"):
        raise ValueError(f"layout must be 'nav' or 'pages', got {layout!r}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    entries = _build_banks(
        input_dir, nlp=nlp, count_per_type=count_per_type,
        types=types, use_glosses=use_glosses,
        kb=load_kb(kb_path) if kb_path else None, macrons=macrons,
        vocab_data=VocabularyData(words_dir=words_dir) if words_dir else None,
    )
    if layout == "nav":
        api = ({"url": api_url.rstrip("/"), "types": types if types is not None else _SITE_TYPES,
                "count": count_per_type} if api_url else None)
        _write_nav_site(out, entries, api=api, schedule=schedule, report_url=report_url)
    else:
        _write_pages_site(out, entries, schedule=schedule, report_url=report_url)
    return entries


# -- CLI ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="latincy-build-site",
        description="Build a static Latin drill site from a folder of txt/txtd files.",
    )
    parser.add_argument("input_dir", help="Folder of .txt/.txtd files")
    parser.add_argument("output_dir", help="Folder to write the static site into")
    parser.add_argument("--model", default="la_core_web_lg", help="spaCy model (default: la_core_web_lg)")
    parser.add_argument("--count", type=int, default=8, help="Exercises per type per text (default: 8)")
    parser.add_argument("--layout", choices=["nav", "pages"], default="nav",
                        help="nav: one self-contained index.html (default); pages: one page per text")
    parser.add_argument("--types", nargs="+", default=None, metavar="TYPE",
                        help=f"Exercise types to generate (default: {' '.join(_SITE_TYPES)})")
    parser.add_argument("--kb", default=None, metavar="JSONL",
                        help="Optional entity knowledge base (latincy-kb JSONL) for who-is-who hints")
    # Hidden until latincy-macronizer is on PyPI (PJB 2026-12-11).
    parser.add_argument("--macrons", action="store_true", help=argparse.SUPPRESS)
    # Hidden until the API server (latincy-learn-site) is public (PJB 2026-12-11).
    parser.add_argument("--api", default=None, metavar="URL", help=argparse.SUPPRESS)
    parser.add_argument("--no-schedule", action="store_true",
                        help="Pick each round at random; default is by what the learner has due "
                             "and has not met (state kept in the browser)")
    parser.add_argument("--report-url", default=None, metavar="URL",
                        help="Also POST each report a learner files to URL as JSON "
                             "(e.g. http://localhost:8000/api/v1/reports/); default keeps reports in the browser")
    parser.add_argument("--words-dir", default=None, metavar="DIR",
                        help="Folder of latincy-words outputs (none ships with the package): "
                             "latin-wordcounts.tsv weights which words are asked about, and "
                             "latin-collocations.tsv (word1, word2, PPMI) adds semantic_pair cards")
    args = parser.parse_args(argv)

    if args.words_dir and not Path(args.words_dir).is_dir():
        print(f"Error: --words-dir {args.words_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    from latincy_learn._model import require_spacy

    spacy = require_spacy()

    print(f"Loading model: {args.model}…")
    nlp = spacy.load(args.model)
    print(f"Building site from {args.input_dir} → {args.output_dir}")
    entries = build_site(
        args.input_dir, args.output_dir, nlp=nlp, count_per_type=args.count,
        types=args.types, layout=args.layout, kb_path=args.kb, macrons=args.macrons,
        api_url=args.api, schedule=not args.no_schedule, report_url=args.report_url,
        words_dir=args.words_dir,
    )
    if not entries:
        print("No drillable texts found.", file=sys.stderr)
        sys.exit(1)
    total = sum(e["total"] for e in entries)
    what = "index.html" if args.layout == "nav" else f"{len(entries)} pages + index.html"
    print(f"Wrote {what} ({total} exercises) at {datetime.now(timezone.utc).isoformat()}")
    for e in entries:
        where = f"#t-{e['slug']}" if args.layout == "nav" else f"{e['slug']}.html"
        print(f"  {where}  ·  {e['title']}  ·  {e['total']} exercises")


if __name__ == "__main__":
    main()
