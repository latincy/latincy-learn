"""Optional latincy-lexicon adapter: inflection generation + principal parts.

latincy-lexicon bundles Whitaker's Words (DICTLINE + INFLECTS) with a
``Generator`` (lemma -> every inflected form, with UD features) and a
lexicon whose entries format as textbook principal parts. Those two
resources turn whole families of textbook drills from "needs a generator"
into projections: change the tense / number / person (Initium's "Verte in
tempus perfectum"), fill a full declension chart (D'Ooge §505), supply the
principal parts (D'Ooge §515).

Everything here is optional. ``available()`` is False when latincy-lexicon
is not installed, and every helper then returns ``None`` — the exercise
types that need it declare the ``lexicon`` pseudo-layer and are skipped
with an install hint (see ``generation.available_types``).

The bundled data is parsed once (~5 s cold, cached on disk by
latincy-lexicon) and held in-process.
"""
from __future__ import annotations

import functools
from typing import Any, NamedTuple

# Features that define a paradigm cell. Others (Aspect, etc.) are handled
# specially below or ignored.
_CELL_KEYS = ("Case", "Number", "Gender", "Person", "Tense", "Mood", "Voice", "VerbForm", "Degree")

# Features a match must carry when the target specifies them — a generated
# form without them is the wrong cell, not a syncretic one. Gender is absent
# from syncretic adjective forms (``magnis``) and so is deliberately not here.
_REQUIRED_KEYS = ("Case", "Number", "Person", "Tense", "Mood", "Voice", "VerbForm")

# UD UPOS -> Whitaker's POS (the generator's ``pos=`` filter).
_UD_TO_WW_POS = {
    "VERB": "V", "AUX": "V", "NOUN": "N", "PROPN": "N",
    "ADJ": "ADJ", "ADV": "ADV", "PRON": "PRON", "DET": "PRON", "NUM": "NUM",
}


def available() -> bool:
    """True when latincy-lexicon is importable."""
    try:
        import latincy_lexicon  # noqa: F401
    except ImportError:
        return False
    return True


@functools.lru_cache(maxsize=1)
def _generator() -> Any:
    """The Whitaker's ``Generator``, built from latincy-lexicon's bundled data."""
    if not available():
        return None
    try:
        from latincy_lexicon import build

        if hasattr(build, "build_generator"):          # latincy-lexicon >= 0.14
            return build.build_generator()
        from latincy_lexicon.generator import Generator

        build.build_analyzer()  # warms/creates the cached analyzer payload
        return Generator.from_json(build._analyzer_cache_file(build.data_dir()))
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _lexicon() -> dict[str, list[dict]] | None:
    if not available():
        return None
    try:
        from latincy_lexicon import build

        return build.build_lexicon()
    except Exception:
        return None


def parse_feats(feats: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in str(feats or "").split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


_Row = tuple[str, tuple[tuple[str, str], ...], bool]   # (form, feats, alternate)

# Whitaker's frequency codes, most frequent first (X: not rated).
_FREQ_ORDER = "ABCDEFIMNX"


class _Entry(NamedTuple):
    """One dictionary entry's paradigm, with the Whitaker's facts used to
    choose between homographs."""

    rows: tuple[_Row, ...]
    freq: str = ""
    verb_kind: str = ""
    declension: int = 0
    stems: tuple[str, ...] = ()


def _stems(parts: Any) -> tuple[str, ...]:
    """Dictionary stems as a comparison key (``zzz`` marks a missing stem)."""
    return tuple(str(p).lower() for p in parts or () if p and p != "zzz")


def _freq_rank(freq: Any) -> int:
    i = _FREQ_ORDER.find(str(freq or "X")[:1])
    return i if i >= 0 else len(_FREQ_ORDER)


def _real_row(entry: dict, feats: dict[str, str]) -> bool:
    """False for cells the generator fills by rule but the word does not have."""
    # A deponent has no active finite forms or active infinitive (abutis, loquere).
    if entry.get("verb_kind") == "DEP" and feats.get("Voice") == "Act" and feats.get("VerbForm") in ("Fin", "Inf"):
        return False
    # An adjective listed without comparison has empty stems there: the
    # generator still emits bare endings (romanus -> "oribus", "mis").
    if feats.get("Degree") == "Cmp" and "stem3" in entry and not entry.get("stem3"):
        return False
    if feats.get("Degree") == "Sup" and "stem4" in entry and not entry.get("stem4"):
        return False
    return True


@functools.lru_cache(maxsize=4096)
def _paradigms_cached(lemma: str, ww_pos: str | None) -> tuple[_Entry, ...]:
    """One paradigm per dictionary entry of ``lemma`` (Whitaker's often has
    several: *pario* 3rd-conj "bear" vs 1st-conj "settle a debt")."""
    gen = _generator()
    if gen is None or not lemma:
        return ()

    def rows(forms: Any, entry: dict | None = None) -> tuple[_Row, ...]:
        out = []
        for f in forms:
            feats = parse_feats(f.feats)
            if entry is None or _real_row(entry, feats):
                out.append((f.form, tuple(sorted(feats.items())), bool(f.alternate)))
        return tuple(out)

    try:
        entries = [e for e in gen.lookup(lemma) if ww_pos is None or e.get("pos") in (ww_pos, "VPAR", "SUPINE")]
        per_entry = []
        for e in entries:
            if hasattr(gen, "generate_entry"):          # latincy-lexicon >= 0.14: public, post-processed
                forms = gen.generate_entry(e, lemma, include_variants=True)
            else:
                forms = gen._generate_entry(e, lemma)
            r = rows(forms, e)
            if r:
                per_entry.append(_Entry(
                    r, str(e.get("freq") or ""), str(e.get("verb_kind") or ""),
                    e.get("decl_which") if isinstance(e.get("decl_which"), int) else 0,
                    _stems(e.get(k) for k in ("stem1", "stem2", "stem3", "stem4")),
                ))
        if ww_pos == "V":
            # Whitaker's 8th "conjugation" holds stray archaic forms (capso,
            # amasso) beside the verb's real entry: never the paradigm.
            per_entry = [p for p in per_entry if p.declension != 8] or per_entry
        if per_entry:
            return tuple(per_entry)
    except Exception:
        pass  # private per-entry API moved: fall back to the merged paradigm
    try:
        merged = rows(gen.generate(lemma, pos=ww_pos, sort="paradigm", include_variants=True))
        return (_Entry(merged),) if merged else ()
    except Exception:
        return ()


def _core(entry: _Entry) -> frozenset[tuple[str, tuple[tuple[str, str], ...]]]:
    """The standard forms of an entry: what makes two entries one paradigm.
    The locative is left out (Whitaker's lists *locus* with and without it)."""
    return frozenset((form, feats) for form, feats, alternate in entry.rows
                     if not alternate and ("Case", "Loc") not in feats)


def _select(entries: tuple[_Entry, ...], attested: str | None) -> _Entry | None:
    """The one entry to inflect from, or None when the choice would be a guess.

    The entry that generates ``attested`` wins; among several, the most
    frequent in Whitaker's (*dico* "say" over *dico* "dedicate"). Entries of
    one frequency are one word when they share declension and present stems
    (*confero*: supine ``collat-`` / ``conlat-``); otherwise (*vis*: stems
    ``v-`` / ``vir-``; *volo*: ``velle`` / ``volare``) they are not merged
    and not guessed between.
    """
    from latincy_learn.text import fold

    if attested and len(entries) > 1:
        key = fold(attested)
        hits = tuple(e for e in entries if any(fold(f) == key for f, _, _ in e.rows))
        entries = hits or entries
    if len(entries) <= 1:
        return entries[0] if entries else None
    best = min(_freq_rank(e.freq) for e in entries)
    top = [e for e in entries if _freq_rank(e.freq) == best]
    if len({_core(e) for e in top}) > 1 and len({(e.declension, e.stems[:2]) for e in top}) > 1:
        return None
    return top[0]


@functools.lru_cache(maxsize=8192)
def _chosen(lemma: str, ww_pos: str | None, attested: str | None) -> _Entry | None:
    """:func:`_select` over the entries of ``lemma``, remembered (the factories ask per token and per cell)."""
    return _select(_paradigms_cached(lemma, ww_pos), attested)


def _passive_is_fio(lemma: str) -> bool:
    """*facio* and its compounds in *-facio* (*patefacio*, *calefacio*) take
    their present-system passive from *fio* (*fit*, *fieri*), which the
    generator writes as *facitur*, *faci*. The *-ficio* compounds
    (*efficitur*) are regular."""
    from latincy_learn.text import fold

    return fold(lemma).endswith("facio")


def _personal_passive(feats: dict[str, str]) -> bool:
    return feats.get("Voice") == "Pass" and feats.get("VerbForm", "Fin") in ("Fin", "Inf")


def paradigm(
    lemma: str,
    upos: str = "",
    attested: str | None = None,
    include_alternates: bool = False,
) -> list[tuple[str, dict[str, str]]]:
    """The textbook forms of ``lemma`` as ``(form, feats)``.

    The forms come from one dictionary entry, so a homograph lemma never
    mixes paradigms: the entry that generates ``attested`` (a form the
    passage actually uses), else the most frequent one; empty when that
    does not settle it (see :func:`_select`).

    Alternates (Plautine ``servassit``) are dropped only where the same cell
    also has a non-alternate form. latincy-lexicon's ``alternate`` flag
    over-flags in places — the standard forms of irregular verbs (``it``,
    ``fert``, ``esse``) and both genitives of some ``-ium`` nouns
    (``consilii`` / ``consili``) — and dropping every flagged form would
    leave those cells empty. ``include_alternates`` keeps everything. Empty
    when the package is missing or the lemma is unknown.
    """
    entry = _chosen(lemma.lower(), _UD_TO_WW_POS.get(upos), attested)
    if entry is None:
        return []
    rows = entry.rows
    if _passive_is_fio(lemma):
        rows = tuple(r for r in rows if not _personal_passive(dict(r[1])))
    clean_cells = {feats for _, feats, alternate in rows if not alternate}
    out: list[tuple[str, dict[str, str]]] = []
    seen: set[tuple[str, tuple]] = set()
    # Clean forms first within a cell, so callers taking the first match get
    # the textbook form (servaverunt, not servasserunt).
    for form, feats, alternate in sorted(rows, key=lambda r: r[2]):
        if alternate and not include_alternates and feats in clean_cells:
            continue
        if (form, feats) not in seen:
            seen.add((form, feats))
            out.append((form, dict(feats)))
    return out


def entry_info(lemma: str, upos: str = "", attested: str | None = None) -> dict[str, Any]:
    """Whitaker's facts about the entry :func:`paradigm` inflects from:
    ``verb_kind`` (``DEP``, ``TRANS``, ``INTRANS``, ... or ``""``),
    ``declension`` (1-5; 0 unknown) and ``freq``. Empty when there is none."""
    entry = _chosen(lemma.lower(), _UD_TO_WW_POS.get(upos), attested)
    if entry is None:
        return {}
    return {"verb_kind": entry.verb_kind, "declension": entry.declension, "freq": entry.freq}


def canonical(feats: dict[str, str]) -> dict[str, str]:
    """Model features in the generator's tense convention.

    LatinCy follows UD: the imperfect is ``Tense=Past|Aspect=Imp`` and the
    perfect ``Tense=Past|Aspect=Perf``. Whitaker's generator writes the
    imperfect as ``Tense=Imp``. Without this mapping an imperfect target
    would match the perfect (``timuit`` graded right for ``timebat``).
    The future perfect (``Tense=Fut|Aspect=Perf``) is the same in both.
    """
    out = dict(feats)
    aspect = out.get("Aspect")
    if out.get("Tense") == "Past" and aspect == "Imp":
        out["Tense"] = "Imp"
    if not (out.get("Tense") == "Fut" and aspect == "Perf"):
        out.pop("Aspect", None)  # implied by the tense; re-derived when matching
    return out


def _with_aspect(target: dict[str, str]) -> dict[str, str]:
    """Add the Aspect that separates future (Imp) from future perfect (Perf)."""
    out = dict(target)
    if "Aspect" not in out and out.get("Tense") in ("Pres", "Imp"):
        out["Aspect"] = "Imp"
    elif "Aspect" not in out and out.get("Tense") in ("Past", "Pqp"):
        out["Aspect"] = "Perf"
    return out


def matches(form_feats: dict[str, str], target: dict[str, str]) -> bool:
    """Does a generated form fill the cell ``target`` describes?

    Every target feature the form carries must agree; features in
    ``_REQUIRED_KEYS`` must be present. A form without Gender (a syncretic
    adjective ending) matches any requested gender.
    """
    # Future vs future perfect: both are Tense=Fut, told apart only by
    # Aspect=Perf — and the generator gives the simple future no Aspect at
    # all, so "missing" must not count as compatible here.
    if target.get("Tense") == "Fut" and form_feats.get("Tense") == "Fut":
        if (target.get("Aspect") == "Perf") != (form_feats.get("Aspect") == "Perf"):
            return False
    for key, want in target.items():
        if key == "Aspect" and target.get("Tense") == "Fut":
            continue  # settled above
        have = form_feats.get(key)
        if have is None:
            if key in _REQUIRED_KEYS:
                return False
            continue
        if have != want:
            # Common gender fills both Masc and Fem cells.
            if key == "Gender" and have == "Com" and want in ("Masc", "Fem"):
                continue
            return False
    return True


def inflect(
    lemma: str,
    upos: str,
    target: dict[str, str],
    attested: str | None = None,
    include_alternates: bool = False,
) -> list[str]:
    """Surface forms of ``lemma`` filling ``target`` (UD features), best first.

    Only paradigm-defining features of ``target`` are used; ``attested``
    picks the dictionary entry and ``include_alternates`` keeps every
    variant spelling (see :func:`paradigm`). Returns ``[]`` when nothing
    matches or latincy-lexicon is missing.
    """
    want = _with_aspect({k: v for k, v in target.items() if k in _CELL_KEYS or k == "Aspect"})
    out: list[str] = []
    for form, feats in paradigm(lemma, upos, attested=attested, include_alternates=include_alternates):
        if matches(feats, want) and form not in out:
            out.append(form)
    return out


def cell_spellings(
    lemma: str,
    upos: str,
    target: dict[str, str],
    attested: str | None = None,
) -> list[str]:
    """Every spelling a typed answer for the cell ``target`` may take: the
    textbook forms first, then the classical variants (``consili`` beside
    ``consilii``, ``deum`` beside ``deorum``).

    With ``attested``, the cell is the one ``attested`` fills (all its
    features, so a model tag without ``Degree`` or ``Tense`` does not let
    *altioris* stand for *altae*). Of the generator's variants only the
    classical alternations count (:data:`_CLASSICAL_VARIANTS`), not Old
    Latin forms (*patientiad*, *puerom*, *poetabus*). Folded duplicates
    (``Deum``) are dropped. ``[]`` when latincy-lexicon is missing.
    """
    from latincy_learn.text import fold

    want = _with_aspect({k: v for k, v in target.items() if k in _CELL_KEYS or k == "Aspect"})
    every = paradigm(lemma, upos, attested=attested, include_alternates=True)
    cells = [feats for _, feats in every if matches(feats, want)]
    if attested:
        own = [feats for form, feats in every if fold(form) == fold(attested) and matches(feats, want)]
        cells = own or cells
    clean = paradigm(lemma, upos, attested=attested)
    textbook = [f for f, feats in clean if feats in cells]
    # A variant that is another cell's textbook form would grade that mistake
    # right (amare, the infinitive, for amaris); the genitive plural in -um
    # (deum, also the accusative singular) is the one such variant kept.
    elsewhere = {fold(f) for f, feats in clean if feats not in cells}
    out: list[str] = []
    seen: set[str] = set()
    for form, feats in every:
        key = fold(form)
        if key in seen or feats not in cells:
            continue
        if form not in textbook and not any(_variant_of(key, fold(t)) for t in textbook):
            continue
        # The generator lists amare as a textbook form of the cell too: the
        # check holds for every spelling but the passage's own.
        if (key in elsewhere and key != fold(attested or "")
                and not (feats.get("Case") == "Gen" and feats.get("Number") == "Plur" and key.endswith("um"))):
            continue
        seen.add(key)
        out.append(form)
    return out


# Classical spelling alternations of one cell, as (textbook ending, variant
# ending): genitive -ii / -i, genitive plural -orum / -um, perfect -erunt /
# -ere, passive second person -ris / -re.
_CLASSICAL_VARIANTS = (("ii", "i"), ("i", "ii"), ("orum", "um"), ("erunt", "ere"), ("ris", "re"))


def _variant_of(variant: str, textbook: str) -> bool:
    return any(textbook.endswith(a) and variant == textbook[: len(textbook) - len(a)] + b
               for a, b in _CLASSICAL_VARIANTS)


def reinflect(
    lemma: str,
    upos: str,
    feats: dict[str, str],
    orthography: "Orthography | None" = None,
    attested: str | None = None,
    **overrides: str,
) -> str | None:
    """``ambulat`` + ``Tense="Past"`` -> ``ambulavit``: the token's own
    features with ``overrides`` applied, regenerated from the lemma (from the
    dictionary entry that produces ``attested``, the token's own form),
    spelled in the passage's ``orthography``. ``None`` if the cell doesn't
    exist."""
    target = {k: v for k, v in canonical(feats).items() if k in _CELL_KEYS or k == "Aspect"}
    if "Tense" in overrides:
        target.pop("Aspect", None)  # a new tense brings its own aspect
    target.update(overrides)
    forms = inflect(lemma, upos, target, attested=attested)
    if not forms:
        return None
    form = orthography.apply(forms[0]) if orthography else forms[0]
    return match_case(lemma, form)


def match_case(model: str, form: str) -> str:
    """Give ``form`` the capitalization of ``model`` (``Iuppiter`` -> ``Iovem``)."""
    if model[:1].isupper() and form[:1].islower():
        return form[:1].upper() + form[1:]
    return form


class Orthography:
    """The passage's spelling conventions, applied to generated forms.

    Whitaker's emits ``j`` and ``v`` (``majoribus``, ``ambulavit``); a passage
    printed with ``i`` / ``u`` only (``Iuppiter``, ``Argiuorum``) must get its
    answers and distractors in the same spelling, or the right answer is the
    odd one out.

    Build it from the text as the learner sees it
    (:func:`latincy_learn.display.sentence_text`), not from the model's
    u-only ``Token.text``: a passage printed with v keeps Whitaker's v.
    """

    def __init__(self, text: str) -> None:
        low = (text or "").lower()
        self.no_j = "j" not in low
        self.no_v = "v" not in low and "u" in low

    def apply(self, form: str) -> str:
        if self.no_j:
            form = form.replace("j", "i").replace("J", "I")
        if self.no_v:
            form = form.replace("v", "u").replace("V", "U")
        return form

    def show(self, word: str) -> str:
        """A word that does not come from Whitaker's (a model lemma, written
        u-only) in the passage's spelling: v restored where it prints v."""
        if self.no_v or not word or ("u" not in word and "U" not in word):
            return self.apply(word) if word else word
        from latincy_learn.display import normalize_uv

        return self.apply(normalize_uv(word))


@functools.lru_cache(maxsize=8192)
def gloss(lemma: str, upos: str, attested: str | None = None) -> str:
    """The first sense of ``lemma``'s dictionary entry, or "".

    The entry is looked up by lemma and part of speech, not by the form:
    *iam* (ADV) is "now, already", where Whitaker's also parses the form as
    a future of *eo* (*i-* + *-am*, "go, walk"). Among homographs of one part of speech the
    entry :func:`paradigm` inflects from is taken (``attested`` selects it:
    *sinu* is *sinus*, 4th declension; *dico* "say" before *dico*
    "dedicate"); "" when that choice is open or the lexicon has no entry
    of that part of speech under the lemma. Entries that share declension,
    stems and frequency are not told apart (*malus* "mast" and *malus*
    "apple tree"): the first listed is taken.
    """
    lex = _lexicon()
    if not lex or not lemma or not upos:
        return ""
    try:
        from latincy_lexicon.align.normalize import normalize_latin

        key = normalize_latin(lemma)
    except Exception:
        key = lemma.lower()
    ww_pos = _UD_TO_WW_POS.get(upos)
    try:
        entries = [e for e in lex.get(key) or []
                   if e.get("glosses")
                   and (upos in e["ud_pos"] if e.get("ud_pos") else e.get("pos") == ww_pos)]
        if len(entries) > 1:
            chosen = _chosen(lemma.lower(), ww_pos, attested)
            if chosen is None:
                return ""
            if chosen.stems:   # the merged paradigm (no per-entry generation) names no entry
                entries = [e for e in entries
                           if (e.get("decl_which") if isinstance(e.get("decl_which"), int) else 0) == chosen.declension
                           and _stems(e.get("principal_parts")) == chosen.stems]
            if entries:
                best = min(_freq_rank(e.get("freq")) for e in entries)
                entries = [e for e in entries if _freq_rank(e.get("freq")) == best]
        if not entries:
            return ""
        text = str(entries[0]["glosses"][0]).strip()
    except Exception:
        return ""
    try:
        from latincy_lexicon import strip_usage_note

        return str(strip_usage_note(text) or text).strip()
    except Exception:
        return text


def principal_parts(lemma: str, upos: str = "", attested: str | None = None) -> str | None:
    """Textbook principal parts (``ambulo, ambulare, ambulavi, ambulatum``;
    ``rex, regis, m.``) for ``lemma``, or None.

    Only entries of part of speech ``upos`` count (the noun *furor* is not
    *furor, furari*), and the parts are those of the entry :func:`paradigm`
    inflects from (``attested`` selects it): None when that choice is open
    or the lexicon has no such entry (*capio* is listed only as ``capsi``).
    """
    lex = _lexicon()
    if not lex or not lemma:
        return None
    try:
        from latincy_lexicon import format_principal_parts
        from latincy_lexicon.align.normalize import normalize_latin
    except ImportError:
        return None
    entries = lex.get(normalize_latin(lemma)) or []
    ww_pos = _UD_TO_WW_POS.get(upos)
    if upos:
        # ``ud_pos`` is a list (["AUX", "VERB"]); without it, Whitaker's own POS.
        entries = [e for e in entries
                   if (upos in e["ud_pos"] if e.get("ud_pos") else e.get("pos") == ww_pos)]
    found: list[tuple[dict, str]] = []
    for entry in entries:
        try:
            pp = format_principal_parts(entry)
        except Exception:
            pp = None
        if pp:
            found.append((entry, pp))
    if not found:
        return None
    generated = _paradigms_cached(lemma.lower(), ww_pos)
    chosen = _chosen(lemma.lower(), ww_pos, attested)
    if generated and chosen is None:
        return None
    if chosen is not None and chosen.stems:
        found = [(e, pp) for e, pp in found if _stems(e.get("principal_parts")) == chosen.stems]
        if not found:
            return None
    best = min(_freq_rank(e.get("freq")) for e, _ in found)
    parts = {pp for e, pp in found if _freq_rank(e.get("freq")) == best}
    return parts.pop() if len(parts) == 1 else None
