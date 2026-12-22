"""Reader for plaintext + ``.txtd`` teacher inputs.

``.txtd`` is a light, human-authorable document format (used by LatinCy reading editions):
YAML-ish front matter between ``---`` fences, ``--- N`` section markers, and
paragraphs that may carry ``@Speaker:`` line labels. We **read** the convention
without importing any reading app — same independence rule as the latincy-vocab
adapter: honor the format, couple to no code.

A plain ``.txt`` file is just a txtd with no front matter and no markers.
"""
from __future__ import annotations

import re
from pathlib import Path

_FRONT_MATTER = re.compile(r"\A\s*---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.S)
_SECTION_MARKER = re.compile(r"^---\s+\S.*$")   # e.g. "--- 1", "--- 12a"
_SPEAKER_LABEL = re.compile(r"@\w+:\s*")          # "@Laelius: ..." -> "..."

_TEXT_SUFFIXES = (".txt", ".txtd")


def _parse_front_matter(block: str) -> dict:
    """Minimal YAML-ish parse: ``key: value``, ``[a, b]`` lists, quoted strings.

    Deliberately dependency-free; good enough for the flat metadata teachers use.
    """
    meta: dict = {}
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if value.startswith("[") and value.endswith("]"):
            parsed: object = [
                item.strip().strip("\"'")
                for item in value[1:-1].split(",")
                if item.strip()
            ]
        else:
            parsed = value.strip("\"'")
        meta[key] = parsed
    return meta


def parse_txtd(raw: str) -> tuple[dict, str]:
    """Parse a txtd/txt string into ``(metadata, clean_text)``.

    Strips front matter, ``--- N`` section markers, and ``@Speaker:`` labels,
    leaving clean running text suitable for the exercise generator.
    """
    meta: dict = {}
    body = raw
    match = _FRONT_MATTER.match(raw)
    if match:
        meta = _parse_front_matter(match.group(1))
        body = match.group(2)

    lines: list[str] = []
    for line in body.splitlines():
        if _SECTION_MARKER.match(line):
            continue
        lines.append(_SPEAKER_LABEL.sub("", line))

    # Collapse blank runs, trim.
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return meta, text


def read_text_file(path: str | Path) -> tuple[dict, str]:
    """Read and parse a single txtd/txt file → ``(metadata, clean_text)``."""
    return parse_txtd(Path(path).read_text(encoding="utf-8"))


def iter_text_files(directory: str | Path) -> list[Path]:
    """Return sorted ``.txt``/``.txtd`` files directly under *directory*."""
    d = Path(directory)
    return sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in _TEXT_SUFFIXES
    )
