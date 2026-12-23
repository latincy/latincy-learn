"""The catalog stays in step with the code."""
from latincy_learn import catalog
from latincy_learn.generation import ALL_TYPES, required_layers


def test_every_generated_type_is_cataloged_as_built():
    built = {e.name for e in catalog.entries() if e.status == "built"}
    assert set(ALL_TYPES) <= built


def test_built_layers_come_from_the_classes():
    for e in catalog.entries():
        if e.status == "built":
            assert set(e.layers) == required_layers(e.name), e.name


def test_unbuilt_rows_say_what_they_need():
    for e in catalog.entries():
        assert e.family in catalog.FAMILIES, e.name
        if e.status != "built":
            assert e.needs, e.name


def test_names_unique_and_cli(capsys):
    names = [e.name for e in catalog.entries()]
    assert len(names) == len(set(names))
    catalog.main(["--status", "blocked"])
    out = capsys.readouterr().out
    assert "dictation" in out and "text-to-speech" in out


def test_readme_tables_are_generated_from_the_catalog():
    """README's exercise-types section is `latincy-learn-catalog --readme`, verbatim."""
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- catalog:begin")[1].split("-->", 1)[1].split("<!-- catalog:end -->")[0]
    assert block.strip() == catalog.readme_block().strip()


def test_readme_block_covers_every_built_row():
    built = [e for e in catalog.entries() if e.status == "built"]
    assert {e.name for e in built} == set(catalog.DOES)
    block = catalog.readme_block()
    for e in built:
        assert block.count(f"| `{e.name}` |") == 1, e.name
    assert catalog.short_locator("D'Ooge §34 'give the number and case, and the use'") == "D'Ooge §34"
    assert catalog.short_locator("A New Latin Primer, Authors' Foreword (imitation)") == "A New Latin Primer, Authors' Foreword"


def test_every_source_locator_names_a_cited_work():
    for e in catalog.entries():
        for locator in e.sources:
            assert catalog.work_for(locator), (e.name, locator)
    keys = [w.key for w in catalog.WORKS]
    assert len(keys) == len(set(keys))
    assert not any(a != b and a.startswith(b) for a in keys for b in keys)


def test_readme_and_citation_file_carry_the_works_cited():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    block = (root / "README.md").read_text(encoding="utf-8").split("<!-- works:begin")[1].split("<!-- works:end -->")[0]
    assert [ln for ln in block.splitlines() if ln.startswith("- ")] == [catalog.cite(w) for w in catalog.WORKS]
    cff = (root / "CITATION.cff").read_text(encoding="utf-8").split("references:")[1]
    # The works cited, plus the example passage in examples/ (credited, not a model for any type).
    books = re.findall(r'- type: book\n    abbreviation: "([^"]+)"', cff)
    assert sorted(books) == sorted([w.key for w in catalog.WORKS] + ["Fabulae Faciles"])
    for w in catalog.WORKS:
        assert f'title: "{w.title}"' in cff and f'url: "{w.url}"' in cff and f"year: {w.year}" in cff, w.key


def test_readme_carries_the_select_bibliography(capsys):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- bibliography:begin")[1].split("<!-- bibliography:end -->")[0]
    expected = [f"- {ref}" for ref in catalog.BIBLIOGRAPHY]
    assert [ln for ln in block.splitlines() if ln.startswith("- ")] == expected
    catalog.main(["--bibliography"])
    assert capsys.readouterr().out.splitlines() == expected


def test_works_cli(capsys):
    catalog.main(["--works"])
    assert capsys.readouterr().out.splitlines() == [catalog.cite(w) for w in catalog.WORKS]


def test_readme_extras_table_is_generated_and_matches_pyproject(capsys):
    """The extras table is `latincy-learn-catalog --extras`, and names what pyproject installs."""
    import re
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- extras:begin")[1].split("-->", 1)[1].split("<!-- extras:end -->")[0]
    assert block.strip() == catalog.extras_block().strip()

    declared = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    names = {extra: sorted(re.split(r"[\[<>=!~ ]", req, maxsplit=1)[0] for req in reqs) for extra, reqs in declared.items()}
    assert names == {name: sorted(packages) for name, packages, _ in catalog.EXTRAS}

    lexicon_row = next(line for line in block.splitlines() if line.startswith("| `[lexicon]`"))
    for name in ("transform", "principal_parts", "principal_parts_extended", "decline_typed", "synopsis", "participle_rewrite"):
        assert f"`{name}`" in lexicon_row

    catalog.main(["--extras"])
    assert capsys.readouterr().out.strip() == catalog.extras_block()


def test_card_instructions_are_the_readme_lines():
    """One wording: a card's instruction is its row of the README table, as a sentence."""
    from pathlib import Path

    from latincy_learn.exercises.recall import RecallExercise

    assert catalog.instruction("recall") == "Reproduce a sentence after a timed look."
    ex = RecallExercise()
    ex.prepare("Gallia est omnis divisa.")
    assert ex.present()["instruction"] == catalog.instruction("recall")

    exercises = Path(catalog.__file__).parent / "exercises"
    slotted = [p.name for p in exercises.glob("*.py") if "instruction>>" in p.read_text(encoding="utf-8")]
    assert slotted == []
