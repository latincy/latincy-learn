"""Tests for the static site generator (Tier 1): nav (default) and pages layouts."""
import json
import re

import pytest

from tests.conftest import make_mock_nlp
from latincy_learn.site import build_site


def _texts_dir(tmp_path):
    d = tmp_path / "texts"
    d.mkdir()
    (d / "perseus.txtd").write_text(
        "---\nwork: Perseus\nauthor: Ritchie\ngenre: reader\n---\n\n--- 1\n\nGallia est omnis divisa.\n"
    )
    (d / "caesar.txt").write_text("Gallia est omnis divisa in partes tres.")
    return d


class TestNavLayout:
    """The default: one self-contained index.html, left nav, one page at a time."""

    @pytest.fixture
    def site(self, tmp_path):
        out = tmp_path / "site"
        entries = build_site(_texts_dir(tmp_path), out, nlp=make_mock_nlp(), count_per_type=2)
        return out, entries, (out / "index.html").read_text()

    def test_single_file_output(self, site):
        out, entries, _ = site
        assert len(entries) == 2
        assert sorted(p.name for p in out.iterdir()) == ["index.html"]

    def test_self_contained(self, site):
        _, _, page = site
        assert "window.LatincyDrills" in page          # engine inlined
        assert ".latincy-drills .card" in page         # drill.css inlined
        assert "--accent: #1d70c7" in page             # house site.css inlined
        assert 'href="site.css"' not in page
        assert 'src="drill_engine.js"' not in page
        assert "fetch(" not in page

    def test_banks_inlined_as_valid_json(self, site):
        _, entries, page = site
        m = re.search(r"window\.__BANKS__ = (\{.*?\});\n", page, re.S)
        assert m, "inlined banks assignment not found / malformed"
        banks = json.loads(m.group(1))
        assert set(banks) == {e["slug"] for e in entries} == {"perseus", "caesar"}
        assert all(isinstance(v, list) and v for v in banks.values())

    def test_one_page_per_text_and_per_type(self, site):
        _, entries, page = site
        for e in entries:
            assert f'data-page="t-{e["slug"]}"' in page
            assert f'id="page-t-{e["slug"]}"' in page
        types = {t for e in entries for t in e["counts"]}
        assert types  # mock nlp yields at least morph_parse
        for t in types:
            assert f'data-page="f-{t}"' in page
            assert f'id="page-f-{t}" data-type="{t}"' in page

    def test_metadata_in_nav(self, site):
        _, _, page = site
        assert "Perseus" in page
        assert "Ritchie" in page
        assert "drills</small>" in page

    def test_bad_layout_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            build_site(_texts_dir(tmp_path), tmp_path / "s", nlp=make_mock_nlp(), layout="tabs")


class TestPagesLayout:
    def test_builds_pages_and_index(self, tmp_path):
        nlp = make_mock_nlp()
        out = tmp_path / "site"
        entries = build_site(_texts_dir(tmp_path), out, nlp=nlp, count_per_type=2, layout="pages")
        assert len(entries) == 2
        assert (out / "index.html").exists()
        for e in entries:
            assert (out / f"{e['slug']}.html").exists()

    def test_pages_are_self_contained(self, tmp_path):
        """The drill page inlines its bank and never fetches at view time."""
        nlp = make_mock_nlp()
        out = tmp_path / "site"
        build_site(_texts_dir(tmp_path), out, nlp=nlp, count_per_type=2, layout="pages")
        page = (out / "perseus.html").read_text()
        assert "window.__BANK__" in page
        assert '"type"' in page          # bank JSON inlined
        assert "fetch(" not in page      # no network calls
        assert "Perseus" in page         # title from front matter
        # The drill engine is a sibling asset (single-sourced package data);
        # the page mounts it rather than carrying its own copy of the runtime.
        assert "LatincyDrills.mount" in page
        assert (out / "drill_engine.js").exists()
        assert (out / "drill.css").exists()
        engine = (out / "drill_engine.js").read_text()
        assert "window.LatincyDrills" in engine
        assert "fetch(" not in engine

    def test_inlined_bank_is_valid_json_assignment(self, tmp_path):
        """Guard against the inlining producing broken JS (e.g. '[...] []')."""
        nlp = make_mock_nlp()
        out = tmp_path / "site"
        build_site(_texts_dir(tmp_path), out, nlp=nlp, count_per_type=2, layout="pages")
        page = (out / "perseus.html").read_text()
        m = re.search(r"window\.__BANK__ = (\[.*?\]);", page, re.S)
        assert m, "inlined bank assignment not found / malformed"
        data = json.loads(m.group(1))  # raises if not valid JSON
        assert isinstance(data, list) and len(data) >= 1

    def test_index_lists_metadata(self, tmp_path):
        nlp = make_mock_nlp()
        out = tmp_path / "site"
        build_site(_texts_dir(tmp_path), out, nlp=nlp, count_per_type=2, layout="pages")
        idx = (out / "index.html").read_text()
        assert "Perseus" in idx
        assert "Ritchie" in idx
        assert "exercises" in idx


def test_prose_slots_render_visibly_and_stay_detectable():
    """A raw slot would parse as an invisible <pjb:> tag. Built pages show it
    escaped, and keep the raw form in a comment for check-placeholders."""
    from latincy_learn.site import _visible_slots

    slot = "<<" + "PJB: a heading>>"                  # built at runtime: not itself a slot
    out = _visible_slots(f"<h1>{slot}</h1>")
    assert out == f"<h1>&lt;&lt;PJB: a heading&gt;&gt;<!-- {slot} --></h1>"


def test_built_site_has_no_prose_slots(tmp_path):
    out = tmp_path / "site"
    build_site(_texts_dir(tmp_path), out, nlp=make_mock_nlp(), count_per_type=1,
               api_url="http://localhost:8000/")
    assert "PJB" not in (out / "index.html").read_text()


def test_nav_site_memory_toggle(tmp_path):
    out = tmp_path / "site"
    build_site(_texts_dir(tmp_path), out, nlp=make_mock_nlp(), count_per_type=1)
    page = (out / "index.html").read_text()
    assert 'const MEM_KEY = "latincy-drills-memory"' in page and "memory: memory," in page
    assert "opts.memory && ex.type !== \"word_order\"" in page      # engine side inlined


def test_nav_site_static_by_default_live_with_api(tmp_path):
    """--api adds the regenerate button, the your-text page and the API
    client; without it the page makes no network calls."""
    texts = _texts_dir(tmp_path)
    build_site(texts, tmp_path / "static", nlp=make_mock_nlp(), count_per_type=1)
    static = (tmp_path / "static" / "index.html").read_text()
    assert "__API__" not in static and "fetch(" not in static and 'class="regen' not in static
    assert "__API_JS__" not in static

    out = tmp_path / "live"
    # morph_parse: one mock sentence carries it (mc_cloze makes no card
    # without a passage to draw its wrong options from).
    build_site(texts, out, nlp=make_mock_nlp(), count_per_type=1,
               types=["morph_parse"], api_url="http://localhost:8000/")
    page = (out / "index.html").read_text()
    m = re.search(r"window\.__API__ = (\{.*?\});\n", page, re.S)
    live = json.loads(m.group(1))
    assert live["url"] == "http://localhost:8000" and live["types"] == ["morph_parse"] and live["count"] == 1
    assert set(live["texts"]) == {"perseus", "caesar"} and "Gallia" in live["texts"]["caesar"]
    assert page.count('class="regen ghost"') == 2                 # one per text page
    assert 'data-page="mine"' in page and 'id="page-mine"' in page
    assert "/api/v1/banks/generate" in page


@pytest.mark.parametrize("layout,page", [("nav", "index.html"), ("pages", "perseus.html")])
def test_scheduling_on_by_default_and_switchable(tmp_path, layout, page):
    """The engine is mounted with schedule on, and the cards carry the keys it schedules on."""
    texts = _texts_dir(tmp_path)
    entries = build_site(texts, tmp_path / "on", nlp=make_mock_nlp(), count_per_type=1, layout=layout)
    on = (tmp_path / "on" / page).read_text()
    assert "schedule: true," in on and "__SCHEDULE__" not in on
    assert all(ex["components"] and ex["components"][-1] == f"type:{ex['type']}"
               for e in entries for ex in e["exercises"])
    build_site(texts, tmp_path / "off", nlp=make_mock_nlp(), count_per_type=1, layout=layout, schedule=False)
    assert "schedule: false," in (tmp_path / "off" / page).read_text()


def test_report_url_sends_reports_only(tmp_path):
    """--report-url adds a hook that POSTs report rows, in both layouts; the
    default build has none."""
    import shutil
    import subprocess

    from latincy_learn.site import _report_js

    url = "http://localhost:8000/api/v1/reports/"
    texts = _texts_dir(tmp_path)
    build_site(texts, tmp_path / "plain", nlp=make_mock_nlp(), count_per_type=1)
    assert "--report-url endpoint" not in (tmp_path / "plain" / "index.html").read_text()
    build_site(texts, tmp_path / "nav", nlp=make_mock_nlp(), count_per_type=1, report_url=url)
    assert _report_js(url) in (tmp_path / "nav" / "index.html").read_text()
    entries = build_site(texts, tmp_path / "pages", nlp=make_mock_nlp(), count_per_type=1,
                         layout="pages", report_url=url)
    assert _report_js(url) in (tmp_path / "pages" / f"{entries[0]['slug']}.html").read_text()

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = _report_js(url).removeprefix("<script>").removesuffix("</script>")
    driver = ("const sent = []; let hook;\n"
              "global.window = { LatincyDrills: { onRecord: fn => { hook = fn; } } };\n"
              "global.fetch = (u, o) => { sent.push([u, JSON.parse(o.body)]); return Promise.resolve(); };\n"
              + script +
              "\nhook({ id: 'a', clean: true }); hook({ id: 'b', report: 'both' });\n"
              "console.log(JSON.stringify(sent));\n")
    (tmp_path / "d.js").write_text(driver, encoding="utf-8")
    done = subprocess.run([node, str(tmp_path / "d.js")], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [[url, {"id": "b", "report": "both"}]]


def test_static_claim_only_on_builds_without_network_calls(tmp_path):
    claim = "static, no server, no tracking."
    texts = _texts_dir(tmp_path)
    build_site(texts, tmp_path / "a", nlp=make_mock_nlp(), count_per_type=1)
    assert claim in (tmp_path / "a" / "index.html").read_text()
    build_site(texts, tmp_path / "b", nlp=make_mock_nlp(), count_per_type=1, api_url="http://localhost:8000/")
    build_site(texts, tmp_path / "c", nlp=make_mock_nlp(), count_per_type=1, report_url="http://x/r/")
    entries = build_site(texts, tmp_path / "d", nlp=make_mock_nlp(), count_per_type=1,
                         layout="pages", report_url="http://x/r/")
    for page in (tmp_path / "b" / "index.html", tmp_path / "c" / "index.html",
                 tmp_path / "d" / f"{entries[0]['slug']}.html"):
        text = page.read_text()
        assert claim not in text and "Whitaker's Words</a>." in text and "__STATIC_CLAIM__" not in text
    entries = build_site(texts, tmp_path / "e", nlp=make_mock_nlp(), count_per_type=1, layout="pages")
    assert claim in (tmp_path / "e" / f"{entries[0]['slug']}.html").read_text()


def test_site_without_api_loads_nothing_from_another_host(tmp_path):
    """A build that carries the static claim loads no stylesheet, script, font or image by URL."""
    import re

    loads = re.compile(
        r"""<(?:link|script|img|iframe|source|audio|video)\b[^>]*\b(?:href|src)\s*=\s*["']?(?:https?:)?//"""
        r"""|@import\s|url\(\s*["']?(?:https?:)?//""", re.I)
    calls = re.compile(r"\b(?:fetch|sendBeacon|importScripts|import)\s*\(|XMLHttpRequest|new\s+(?:WebSocket|EventSource)")
    texts = _texts_dir(tmp_path)
    for name, layout in (("nav", "nav"), ("pages", "pages")):
        out = tmp_path / name
        build_site(texts, out, nlp=make_mock_nlp(), count_per_type=1, layout=layout)
        files = [p for p in out.rglob("*") if p.suffix in (".html", ".css")]
        assert files
        for p in files:
            assert not loads.search(p.read_text(encoding="utf-8")), p.name
        scripts = [p for p in out.rglob("*") if p.suffix in (".html", ".js")]
        assert any(p.suffix == ".js" for p in scripts) or layout == "nav"
        for p in scripts:
            text = p.read_text(encoding="utf-8")
            assert not calls.search(text), p.name
            if p.suffix == ".js":
                assert not re.search(r"(?:https?:)?//[\w-]+\.[\w.-]+/", text), p.name


def test_words_dir_adds_semantic_pair(tmp_path, monkeypatch):
    """--words-dir: collocation statistics switch semantic_pair on; nothing else does."""
    import latincy_learn.site as site

    seen = []
    real = site.bank_from_text

    def spy(text, **kw):
        seen.append((list(kw["types"]), kw.get("vocab_data")))
        return real(text, **kw)

    monkeypatch.setattr(site, "bank_from_text", spy)
    texts = _texts_dir(tmp_path)
    words = tmp_path / "words"
    words.mkdir()

    build_site(texts, tmp_path / "a", nlp=make_mock_nlp(), count_per_type=1)
    assert "semantic_pair" not in seen[-1][0] and seen[-1][1] is None

    build_site(texts, tmp_path / "b", nlp=make_mock_nlp(), count_per_type=1, words_dir=words)
    assert "semantic_pair" not in seen[-1][0]            # a folder without the collocations file

    (words / "latin-collocations.tsv").write_text("word1\tword2\tppmi\ngallia\tomnis\t4.2\n", encoding="utf-8")
    build_site(texts, tmp_path / "c", nlp=make_mock_nlp(), count_per_type=1, words_dir=words)
    types, vocab = seen[-1]
    assert types[-1] == "semantic_pair" and vocab.get_collocates("gallia") == [("omnis", 4.2)]

    build_site(texts, tmp_path / "d", nlp=make_mock_nlp(), count_per_type=1, words_dir=words, types=["mc_cloze"])
    assert seen[-1][0] == ["mc_cloze"]                   # an explicit list is not widened
