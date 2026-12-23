"""NLP-driven question factory for dynamic exercise generation."""
from __future__ import annotations

import functools
import random
import re
from typing import Any, Iterator

from latincy_learn.data.vocabulary import VocabularyData
from latincy_learn.data.corpus import Sentence
from latincy_learn.base import Exercise
from latincy_learn.exercises.cloze import ClozeExercise
from latincy_learn.exercises.column_match import STARTER_LEXICON, ColumnMatchExercise
from latincy_learn.exercises.dep_click import (
    RELATIONS,
    DependencyClickExercise,
)
from latincy_learn.exercises.double_cloze import DoubleClozeExercise
from latincy_learn.exercises.free_response_cloze import FreeResponseClozeExercise
from latincy_learn.exercises.match_madness import MatchMadnessExercise
from latincy_learn.exercises.free_translation import FreeTranslationExercise
from latincy_learn.exercises.semantic_pair_cloze import SemanticPairClozeExercise
from latincy_learn.exercises.morph_parse import (
    MORPH_VALUES,
    QUIZ_FEATURES,
    MorphParseExercise,
)
from latincy_learn.exercises.odd_one_out import OddOneOutExercise
from latincy_learn.exercises.tile_assembly import TileAssemblyExercise
from latincy_learn.exercises.translation_match import TranslationMatchExercise
from latincy_learn.exercises.who_is_who import WhoIsWhoExercise
from latincy_learn.data.kb import describe
from latincy_learn.data import lexicon as _lx
from latincy_learn.text import fold
from latincy_learn import display as dsp
from latincy_learn import findings
from latincy_learn import syntax as syn

# Content POS tags suitable for cloze targets
_CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}

# Frequency bounds for cloze target selection
_MIN_RANK = 50      # Skip top-50 (too trivial: et, in, est, non, ...)
_MAX_RANK = 20_000  # Skip beyond 20K (too rare for learners)
_MIN_CHARS = 3      # Skip very short tokens


# -- Salience: how "exercise-worthy" is a token? ------------------------------
#
# A single composable score that ranks tokens as exercise targets/anchors. It
# encodes a tiered notion of interest:
#
#     function words  <  content words (NOUN/VERB/ADJ/ADV)  <  entities
#                          "words of interest"                 "super-content"
#
# Named entities (Perseus, Roma, Iovis) are the referential anchors a reader
# tracks, so they are disproportionately what comprehension questions are
# *about* — they get a multiplicative boost. Frequency shapes the middle tier:
# ultra-common words are deprioritized, ultra-rare ones excluded. Every
# target-selecting factory should consult this rather than re-implement filters.
#
# TODO(docs): write this up someday — the "entities as super-content words"
# salience model is a reusable idea worth documenting across the LatinCy tools.

# POS -> base salience. 0.0 means "never an exercise target on its own".
_POS_SALIENCE: dict[str, float] = {
    "NOUN": 1.0,
    "VERB": 1.0,
    "PROPN": 0.9,
    "ADJ": 0.85,
    "ADV": 0.65,
}

# Multiplier for tokens inside a named-entity span ("super-content words").
_ENTITY_BOOST = 1.75


def salience(
    token: Any,
    *,
    vocab_data: VocabularyData | None = None,
    allow_propn: bool = True,
) -> float:
    """Score a token's exercise-worthiness (0.0 = unusable).

    Composes POS tier x frequency band x entity boost:

    - **POS tier** — content words score by :data:`_POS_SALIENCE`; everything
      else is 0.
    - **Frequency** — when ``vocab_data`` is given, words beyond rank 20K score
      0 (too rare) and top-50 words are penalized (too trivial).
    - **Entity boost** — tokens in a named-entity span are multiplied by
      :data:`_ENTITY_BOOST` (the "super-content word" tier).

    Args:
        token: a spaCy ``Token`` (needs ``.pos_``, ``.text``; uses ``.ent_type_``
            and ``.ent_iob_`` when present).
        vocab_data: optional frequency source.
        allow_propn: if False, proper nouns score 0 (e.g. for cloze blanks, where
            a bare proper-name gap is unfair). Entity *anchoring* should pass True.

    Returns:
        A non-negative float; higher means a better target/anchor.
    """
    pos = getattr(token, "pos_", "")
    base = _POS_SALIENCE.get(pos, 0.0)
    if base == 0.0:
        return 0.0
    if pos == "PROPN" and not allow_propn:
        return 0.0

    text = getattr(token, "text", "")
    if not isinstance(text, str) or len(text) < _MIN_CHARS or not text.isalpha():
        return 0.0

    score = base

    if vocab_data is not None:
        rank = vocab_data.get_rank(text)
        if rank is not None:
            if rank > _MAX_RANK:
                return 0.0  # too rare for a learner
            if rank < _MIN_RANK:
                return 0.0  # too trivial (function-word-like); excluded

    # Entity boost — only when the model actually marked an entity. ent_iob_ of
    # "O" (or empty) means "not in an entity".
    ent_iob = getattr(token, "ent_iob_", "")
    ent_type = getattr(token, "ent_type_", "")
    if isinstance(ent_iob, str) and ent_iob in ("B", "I") and isinstance(ent_type, str) and ent_type:
        score *= _ENTITY_BOOST

    return score


def select_salient_target(
    doc: Any,
    *,
    vocab_data: VocabularyData | None = None,
    allow_propn: bool = False,
    predicate: Any = None,
) -> int | None:
    """Pick a token index by salience-weighted random choice.

    Tokens scoring 0 are excluded; remaining tokens are sampled with probability
    proportional to :func:`salience`, so high-interest words (and entities) are
    preferred without being forced.

    Args:
        doc: a spaCy ``Doc``.
        vocab_data: optional frequency source passed through to ``salience``.
        allow_propn: whether proper nouns are eligible.
        predicate: optional ``token -> bool`` extra filter (e.g. "has morph").
    """
    idxs: list[int] = []
    weights: list[float] = []
    for token in doc:
        if predicate is not None and not predicate(token):
            continue
        s = salience(token, vocab_data=vocab_data, allow_propn=allow_propn)
        if s > 0:
            idxs.append(token.i)
            weights.append(s)

    if not idxs:
        return None
    return random.choices(idxs, weights=weights, k=1)[0]


# -- Sentence gate -------------------------------------------------------------
#
# One rule for every sentence-level type: a sentence the segmenter merged, an
# editor bracketed, or a broken source line is no ground for a card.

_MAX_SENTENCE_WORDS = 40                      # words; punctuation is not counted
_EDITORIAL_MARKS = frozenset("[]<>{}⟨⟩†")
_SENTENCE_END = frozenset(".?!")
_ONE_LETTER_WORDS = frozenset("aeo")          # a (ab), e (ex), o


def _is_word(text: str) -> bool:
    return any(c.isalnum() for c in text)


def sentence_ok(doc: Any, max_words: int = _MAX_SENTENCE_WORDS) -> bool:
    """Is this sentence fit to make a card from?

    False for: an editorial bracket or dagger; a full stop, ``?`` or ``!``
    before the last word (two sentences the segmenter left as one); a stray
    single letter ("Ti. T itum Gracchum": a broken source line); more than
    ``max_words`` words. Reads only ``token.text`` / ``token.pos_``, so it
    works on any doc.
    """
    tokens = list(doc)
    texts = [str(getattr(t, "text", "")) for t in tokens]
    words = [i for i, text in enumerate(texts) if _is_word(text)]
    if not words or len(words) > max_words:
        return False
    for i, text in enumerate(texts):
        if any(c in _EDITORIAL_MARKS for c in text):
            return False
        if i < words[-1] and text and all(c in _SENTENCE_END for c in text):
            # "P ." where a tokenizer splits an abbreviation's stop off.
            if not (text == "." and i and len(texts[i - 1]) == 1 and texts[i - 1].isupper()):
                return False
        if (
            len(text) == 1 and text.isalpha() and text.lower() not in _ONE_LETTER_WORDS
            and getattr(tokens[i], "pos_", "") != "NUM"
            and texts[i + 1:i + 2] != ["."]
        ):
            return False
    return True


def has_finite_root(doc: Any) -> bool:
    """Is the sentence's root a finite predicate (a finite verb, or a word
    with a finite copula / auxiliary)?

    For types that ask for a whole sentence back (recall, tiles, questions,
    rewrites): a heading ("Hannibal, Hamilcaris filius, Karthaginiensis.") or
    a colon fragment ("perfacile esse, …") is not one. True when the doc
    carries no syntax layer: there is nothing to judge by.
    """
    def finite(token: Any) -> bool:
        f = syn.feats(token)
        return f.get("VerbForm") == "Fin" or ("VerbForm" not in f and "Person" in f and "Case" not in f)

    roots = [t for t in doc if syn.dep(t) == "root"]
    if not roots:
        return True
    return all(
        finite(r) or any(syn.base_dep(c) in ("cop", "aux") and finite(c) for c in syn.children(r))
        for r in roots
    )


# -- Names and blank targets -----------------------------------------------------


def _sentence_initial(tokens: list[Any], i: int) -> bool:
    """Is ``tokens[i]`` the first word of its sentence? Works on one sentence
    and on a whole passage (spaCy's ``is_sent_start``, else the punctuation
    before the word)."""
    if getattr(tokens[i], "is_sent_start", None) is True:
        return True
    j = i - 1
    while j >= 0:
        text = str(getattr(tokens[j], "text", ""))
        if _is_word(text):
            return False
        if any(c in ".?!;:" for c in text):
            return True
        j -= 1
    return True


def _in_entity(token: Any) -> bool:
    iob, etype = getattr(token, "ent_iob_", ""), getattr(token, "ent_type_", "")
    return isinstance(iob, str) and iob in ("B", "I") and isinstance(etype, str) and bool(etype)


def _is_name(tokens: list[Any], i: int) -> bool:
    """A proper name: tagged PROPN, or capitalized / entity-tagged after the
    sentence's first word (where a capital says nothing, only the tag does)."""
    token = tokens[i]
    if getattr(token, "pos_", "") == "PROPN":
        return True
    if _sentence_initial(tokens, i):
        return False
    return str(getattr(token, "text", ""))[:1].isupper() or _in_entity(token)


def _keeps_enclitic(token: Any) -> bool:
    """A form the lemmatizer left its -ne on (*Tantaene*, lemma *tantaene*):
    no word to blank, offer or gloss. Adverbs end so by right (*bene*)."""
    form = fold(str(getattr(token, "text", "")))
    lemma = fold(str(getattr(token, "lemma_", "") or ""))
    return getattr(token, "pos_", "") != "ADV" and len(form) > 4 and form == lemma and form.endswith("ne")


def _list_form(tokens: list[Any], i: int) -> str:
    """``tokens[i]`` as a word list shows it: in the passage's spelling, and
    without the capital a sentence start gives a common word (*Tum* ->
    *tum*; *Perseus* keeps his)."""
    word = dsp.surface(tokens[i])
    if _sentence_initial(tokens, i) and not _is_name(tokens, i):
        return dsp.lower_first(word)
    return word


def _passage_docs(nlp: Any, text: str | list[str]) -> list[list[Any]]:
    """The tokens of a passage, one list per sentence when ``text`` is a list
    of sentence strings (so a caller can leave out what the sentence gate
    refused), else one list for the whole text."""
    if isinstance(text, str):
        return [list(nlp(text))]
    return [list(nlp(s)) for s in text]


# What a distractor must share with the answer to fit the blank the same way,
# so that the meaning decides and not the grammar.
_CELL_KEYS: dict[str, tuple[str, ...]] = {
    "NOUN": ("Case", "Number"),
    "PROPN": ("Case", "Number"),
    "ADJ": ("Case", "Number", "Gender"),
    "VERB": ("VerbForm", "Mood", "Tense", "Aspect", "Voice", "Person", "Number"),
}


def _cell(pos: str, feats: dict[str, str]) -> dict[str, str] | None:
    """The paradigm cell of a form (``feats`` in the generator's convention,
    see ``lexicon.canonical``), or None for a form that is no fit blank:
    participles and gerundives (two paradigms at once), uninflected words."""
    keys = _CELL_KEYS.get(pos)
    if keys is None:
        return None
    if pos == "VERB":
        finite = feats.get("VerbForm", "Fin") == "Fin" and "Person" in feats and "Case" not in feats
        if not finite and feats.get("VerbForm") != "Inf":
            return None
    elif not (feats.get("Case") and feats.get("Number")):
        return None
    return {k: feats[k] for k in keys if feats.get(k)}


def _blank_candidates(
    doc: Any,
    vocab_data: VocabularyData | None = None,
    *,
    adverbs: bool = False,
    need_cell: bool = False,
) -> list[tuple[int, float]]:
    """``(index, salience)`` of the tokens that may be blanked.

    Never a name (the gap gives no foothold) and never a form the sentence
    has twice. Adverbs only on request: in a multiple choice every adverb
    fits. ``need_cell`` keeps only forms whose paradigm cell is known.
    """
    tokens = list(doc)
    seen: dict[str, int] = {}
    for token in tokens:
        key = fold(str(getattr(token, "text", "")))
        seen[key] = seen.get(key, 0) + 1
    out: list[tuple[int, float]] = []
    for i, token in enumerate(tokens):
        pos = getattr(token, "pos_", "")
        if pos not in ("NOUN", "VERB", "ADJ") and not (adverbs and pos == "ADV"):
            continue
        if seen[fold(str(token.text))] > 1 or _is_name(tokens, i) or _keeps_enclitic(token):
            continue
        if dsp.in_compound(tokens, i):
            continue    # a gap inside a written word ("______que")
        if need_cell and _cell(pos, _lx.canonical(syn.feats(token))) is None:
            continue
        score = salience(token, vocab_data=vocab_data, allow_propn=False)
        if score > 0:
            out.append((token.i, score))
    return out


def _weighted_order(candidates: list[tuple[Any, float]]) -> list[Any]:
    """The candidates in a salience-weighted random order (no repeats), so a
    factory can fall through to the next one when the first cannot be made."""
    left = list(candidates)
    out: list[Any] = []
    while left:
        k = random.choices(range(len(left)), weights=[w for _, w in left], k=1)[0]
        out.append(left.pop(k)[0])
    return out


def select_cloze_target(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
) -> int | None:
    """Pick a suitable cloze target token index from a sentence.

    Salience-weighted among the nouns, verbs and adjectives. Names are
    excluded (a bare proper-name blank gives the learner no morphological
    foothold), and so are adverbs and any form the sentence has twice.

    Returns token index or None if no suitable target found.
    """
    order = _weighted_order(_blank_candidates(nlp(sentence), vocab_data))
    return order[0] if order else None


def passage_pool(nlp: Any, sentences: list[str]) -> list[dict[str, Any]]:
    """The passage's inflected words as plain dicts: the option pool of the
    blank types.

    ``text``, ``lemma``, ``pos``, ``feats`` (the generator's tense convention,
    see ``lexicon.canonical``) and ``name`` (see :func:`_is_name`). Read
    sentence by sentence, so the caller can leave out what the sentence gate
    refused.
    """
    out: list[dict[str, Any]] = []
    for sentence in sentences:
        tokens = list(nlp(sentence))
        for i, token in enumerate(tokens):
            text = str(getattr(token, "text", ""))
            pos = getattr(token, "pos_", "")
            if pos in _CELL_KEYS and text.isalpha() and len(text) > 1 and not _keeps_enclitic(token):
                out.append({
                    "text": dsp.surface(token),
                    "lemma": str(getattr(token, "lemma_", "") or ""),
                    "pos": pos,
                    "feats": _lx.canonical(syn.feats(token)),
                    "name": _is_name(tokens, i),
                })
    return out


def _like(model: str, form: str) -> str:
    """``form`` with the capital (or none) of ``model``: an option must not
    stand out by its first letter."""
    return form[:1].upper() + form[1:] if model[:1].isupper() else form[:1].lower() + form[1:]


def _reinflected(entry: dict[str, Any], want: dict[str, str]) -> str | None:
    """A passage word's lemma in the cell ``want``, from latincy-lexicon.

    None unless the lexicon also regenerates the form the passage has: a
    lemma it declines otherwise (an irregular noun, a deponent tagged
    active, a homograph) would give a non-word.
    """
    own = _cell(entry["pos"], entry["feats"])
    if own is None:
        return None
    lemma, pos, text = entry["lemma"], entry["pos"], entry["text"]
    if fold(text) not in {fold(f) for f in _lx.inflect(lemma, pos, own, attested=text)}:
        return None
    forms = _lx.inflect(lemma, pos, want, attested=text)
    return forms[0] if forms else None


# UPOS -> the part-of-speech names of the word-list gloss file.
_UPOS_TO_GLOSS_POS = {"NOUN": "noun", "VERB": "verb", "ADJ": "adj", "ADV": "adv", "PROPN": "name"}
_COMMON_RANK = 5000


@functools.lru_cache(maxsize=8)
def _common_lemmas(vocab_data: VocabularyData, gloss_pos: str) -> tuple[str, ...]:
    """Frequent lemmas of one part of speech (the frequency list is u-spelled)."""
    try:
        return tuple(
            lemma for lemma, entry in vocab_data.glosses.items()
            if entry.get("pos") == gloss_pos and lemma.isalpha()
            and (vocab_data.get_rank(fold(lemma)) or _COMMON_RANK + 1) <= _COMMON_RANK
        )
    except Exception:
        return ()


def _common_forms(vocab_data: VocabularyData, pos: str, want: dict[str, str]) -> Iterator[tuple[str, str]]:
    """``(lemma, form)``: frequent words inflected to the cell ``want``, kept
    only where the frequency list has the form within the learner's range
    (so never a non-word, nor a rarity)."""
    lemmas = list(_common_lemmas(vocab_data, _UPOS_TO_GLOSS_POS.get(pos, "")))
    random.shuffle(lemmas)
    for lemma in lemmas[:60]:
        forms = _lx.inflect(lemma, pos, want)
        if forms and (vocab_data.get_rank(fold(forms[0])) or _MAX_RANK + 1) <= _MAX_RANK:
            yield lemma, forms[0]


def _cell_distractors(
    doc: Any,
    target: Any,
    pool: list[dict[str, Any]] | None,
    *,
    vocab_data: VocabularyData | None = None,
    orthography: Any = None,
    other_lemmas: tuple[str, ...] = (),
    reject: Any = None,
    n: int = 3,
) -> list[str]:
    """Up to ``n`` wrong options for the blank at ``target``: words that fit
    it as well as the answer does (same part of speech, same paradigm cell)
    but are another word, so the meaning has to decide.

    Drawn in this order: the passage's own forms (``pool``, see
    :func:`passage_pool`); with latincy-lexicon, the passage's other lemmas
    inflected to the answer's cell; and, only for a sentence that comes
    without its passage (``pool`` is None, the terminal quiz), frequent words
    of ``vocab_data`` inflected likewise. Never a name, a word of this
    sentence, a form of the answer's lemma or of ``other_lemmas``, or a form
    ``reject`` turns down; one option per lemma. No vectors are involved.
    """
    pos = getattr(target, "pos_", "")
    cell = _cell(pos, _lx.canonical(syn.feats(target)))
    if cell is None:
        return []
    answer = dsp.surface(target)
    keys = _CELL_KEYS[pos]
    taken = {fold(str(t.text)) for t in doc}
    lemmas = {fold(str(target.lemma_)), *(fold(lemma) for lemma in other_lemmas)}
    orth = orthography if orthography is not None else _lx.Orthography(dsp.sentence_text(doc))
    out: list[str] = []

    def add(form: str, lemma: str) -> None:
        form = _like(answer, orth.apply(form))
        if (form.isalpha() and fold(form) not in taken and fold(lemma) not in lemmas
                and not (reject is not None and reject(form))):
            taken.add(fold(form))
            lemmas.add(fold(lemma))
            out.append(form)

    entries = [e for e in (pool or []) if e["pos"] == pos and not e["name"]]
    random.shuffle(entries)
    for entry in entries:                       # 1. forms the passage has
        if len(out) >= n:
            break
        # Every cell feature the same, absent ones too: a future is not a
        # future perfect (Aspect), a finite form not an infinitive.
        if all(entry["feats"].get(k) == cell.get(k) for k in keys):
            add(entry["text"], entry["lemma"])
    if len(out) < n and _lx.available():
        want = {**cell, "Degree": "Pos"} if pos == "ADJ" else cell
        for entry in entries:                   # 2. the passage's lemmas, inflected
            if len(out) >= n:
                break
            # No passive of a verb the passage has only in the active (and
            # the reverse): intransitives and deponents lack the other voice.
            if fold(entry["lemma"]) in lemmas or entry["feats"].get("Voice") != cell.get("Voice"):
                continue
            form = _reinflected(entry, want)
            if form:
                add(form, entry["lemma"])
        if pool is None and vocab_data is not None:
            for lemma, form in _common_forms(vocab_data, pos, want):   # 3. no passage
                if len(out) >= n:
                    break
                add(form, lemma)
    return out


def make_cloze_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    passage_tokens: list[dict[str, Any]] | None = None,
    orthography: Any = None,
) -> ClozeExercise | None:
    """Create a prepared ClozeExercise from a sentence, or None if unsuitable.

    Blanks a noun, adjective, finite verb or infinitive and offers three
    other words in the same paradigm cell (:func:`_cell_distractors`;
    ``passage_tokens`` is the passage's :func:`passage_pool`). A target that
    cannot get three is passed over; a sentence without any gives no card.
    """
    doc = nlp(sentence)
    for target_idx in _weighted_order(_blank_candidates(doc, vocab_data, need_cell=True)):
        distractors = _cell_distractors(
            doc, doc[target_idx], passage_tokens, vocab_data=vocab_data, orthography=orthography,
        )
        if len(distractors) < 3:
            continue
        exercise = ClozeExercise(nlp=nlp)
        exercise.prepare(sentence=sentence, target_idx=target_idx, distractors=distractors)
        return exercise
    return None


#: The cues a typed blank can carry: the dictionary form, or an English meaning.
_CUE_KINDS = ("lemma", "gloss")


class CueTurns:
    """Whose turn it is among the cue kinds: :attr:`kind` is the one the
    next card should get; :meth:`made` moves on once a card got it."""

    def __init__(self, kinds: tuple[str, ...] = _CUE_KINDS) -> None:
        self._kinds, self._n = tuple(kinds), 0

    @property
    def kind(self) -> str:
        return self._kinds[self._n % len(self._kinds)]

    def made(self) -> None:
        self._n += 1


_CUE_CHARS = 32   # a cue sits in parentheses inside the sentence


def _cue_gloss(token: Any, vocab_data: VocabularyData | None, glosses: dict[str, str] | None) -> str:
    """An English meaning to cue the blank at ``token`` with, or ""."""
    if _gloss_misfits(token):
        return ""
    # A caller's own map is taken as given. Otherwise the lexicon's entry for
    # the token's lemma, then the passage map (keyed by form: another word may
    # share it); a word-list gloss (Wiktionary's first sense, often not the
    # common one) only where those have none.
    by_key = {fold(form): gloss for form, gloss in (glosses or {}).items()}
    mapped = by_key.get(fold(str(getattr(token, "text", ""))), "")
    raw = mapped if mapped and not isinstance(glosses, PassageGlosses) else (_token_gloss(token) or mapped)
    if not raw and vocab_data is not None:
        found = _word_glosses(vocab_data, token)
        raw = found[0] if found else ""
    if not raw:
        return ""
    # A first sense longer than the cue would be cut mid-phrase ("The state
    # or quality of being"): no gloss then, and the card gets its lemma.
    first = _short_gloss(raw, max_senses=1, max_chars=10_000)
    if len(first) > _CUE_CHARS:
        return ""
    return _short_gloss(raw, max_senses=2, max_chars=_CUE_CHARS)


def _other_spellings(doc: Any, token: Any, orthography: Any = None) -> list[str]:
    """Other spellings of ``token``'s form that a typed answer may take
    (``consilii`` for ``consili``, ``deum`` for ``deorum``), in the passage's
    spelling (``orthography``, else the sentence's) and the token's
    capitalization; ``[]`` without the lexicon, or when the lexicon does not
    generate the token's own form in its tagged cell (the tags are then not
    to be trusted for a cell)."""
    try:
        forms = _lx.cell_spellings(str(token.lemma_), str(token.pos_),
                                   _lx.canonical(syn.feats(token)), attested=str(token.text))
    except Exception:
        return []
    own = fold(str(token.text))
    if own not in {fold(f) for f in forms}:
        return []
    orth = orthography if orthography is not None else _lx.Orthography(dsp.sentence_text(doc))
    text = str(token.text)
    return [_lx.match_case(text, orth.apply(f)) for f in forms if fold(f) != own]


def make_free_response_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    passage_glosses: dict[str, str] | None = None,
    cue_turns: CueTurns | None = None,
    orthography: Any = None,
) -> FreeResponseClozeExercise | None:
    """Create a prepared FreeResponseClozeExercise, or None if unsuitable.

    The blank carries a cue (``display.cue``): the lemma, or an English
    gloss of the word. ``cue_turns`` (:class:`CueTurns`) says which kind
    the card should get (the dispatcher alternates ``lemma`` / ``gloss``
    card by card; without it, the lemma); a word without a gloss (a caller's own
    ``passage_glosses``, the token's own, a map from :func:`passage_glosses`,
    ``vocab_data``, in that order) gets its lemma. A lemma that spells the answer is no
    cue: such a word is blanked only with a gloss.
    """
    doc = nlp(sentence)
    kind = cue_turns.kind if cue_turns is not None else "lemma"
    for target_idx in _weighted_order(_blank_candidates(doc, vocab_data)):
        token = doc[target_idx]
        lemma = dsp.spell_like(doc, str(getattr(token, "lemma_", "") or ""))
        gloss = _cue_gloss(token, vocab_data, passage_glosses)
        giveaway = not lemma or fold(lemma) == fold(str(token.text))
        if kind == "gloss" and gloss:
            cue = {"kind": "gloss", "text": gloss}
        elif not giveaway:
            cue = {"kind": "lemma", "text": lemma}
        elif gloss:
            cue = {"kind": "gloss", "text": gloss}
        else:
            continue
        exercise = FreeResponseClozeExercise(nlp=nlp)
        exercise.prepare(sentence=sentence, target_idx=target_idx, cue=cue,
                         accepted=_other_spellings(doc, token, orthography))
        if cue_turns is not None and cue["kind"] == kind:
            cue_turns.made()
        return exercise
    return None


# Honest instructions: the drill must say what it actually tests.
_INSTR_GLOSS = "Match each Latin word to its English meaning."
_INSTR_LEMMA = "Match each inflected form to its dictionary form (lemma)."

_GLOSS_STOPWORDS = frozenset({"the", "and", "for", "with", "from", "that", "not", "one", "any", "out"})


def _sense_words(gloss: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", gloss.lower()) if len(w) > 2 and w not in _GLOSS_STOPWORDS}


def _distinct_gloss_pairs(items: list[tuple[str, str]], n: int) -> list[tuple[str, str]] | None:
    """``n`` of the pairs, no two sharing a sense word ("shore" for both
    *oris* and *litora*): in a match drill each word has one right partner.
    None when the items do not hold ``n`` such pairs."""
    order = list(items)
    random.shuffle(order)
    picked: list[tuple[str, str]] = []
    used: set[str] = set()
    for form, gloss in order:
        words = _sense_words(gloss)
        if words & used:
            continue
        picked.append((form, gloss))
        used |= words
        if len(picked) == n:
            return picked
    return None


def _select_vocab_pairs(
    num_pairs: int,
    *,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
    vocab_data: VocabularyData | None = None,
) -> tuple[dict[str, str] | None, str]:
    """Pick ``num_pairs`` form->target pairs and the matching instruction.

    Preference: real English **glosses** (Latin->English) > passage form->lemma >
    global form->lemma. Returns ``(None, "")`` if no source has enough pairs.
    """
    # 1. Real Latin -> English (glosses from latincy-lexicon). Targets may be
    #    multi-word ("of the gods"), so only the *form* must be alphabetic.
    if glosses:
        items = [
            (f, str(g).strip()) for f, g in glosses.items()
            if f.isalpha() and len(f) >= _MIN_CHARS and str(g).strip()
        ]
        picked = _distinct_gloss_pairs(items, num_pairs)
        if picked:
            return dict(picked), _INSTR_GLOSS

    # 2/3. Form -> dictionary form (lemma): honest about what it tests — and
    #      only worth testing where the lemma isn't transparent. Regularly
    #      inflected forms (narrantur -> narro, puerum -> puer) give the match
    #      away; keep only stem-changing pairs (fecit -> facio, tulit -> fero),
    #      i.e. those whose first three letters diverge.
    source = lexicon if lexicon else (vocab_data.lookup_lemmas if vocab_data else None)
    if source:
        items = [
            (f, l) for f, l in source.items()
            if f.lower() != l.lower()
            and len(f) >= _MIN_CHARS and len(l) >= _MIN_CHARS
            and f.isalpha() and l.isalpha()
            and f.lower()[:3] != l.lower()[:3]
        ]
        if len(items) >= num_pairs:
            return dict(random.sample(items, num_pairs)), _INSTR_LEMMA

    return None, ""


def make_vocab_exercise(
    vocab_data: VocabularyData | None = None,
    nlp: Any = None,
    num_pairs: int = 4,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
) -> ColumnMatchExercise | None:
    """Create a prepared ColumnMatchExercise, or None if nothing is drill-worthy.

    Prefers real Latin->English (``glosses`` from latincy-lexicon); falls back to
    passage form->lemma (stem-changing pairs only, with an honest instruction).
    When passage sources were given but yield too few pairs, returns None —
    a passage-rooted drill page must not fill up with off-passage vocabulary.
    The built-in starter lexicon is the last resort only when no passage source
    was provided at all (the classic ``vocab_data``-only path).
    """
    selected, instruction = _select_vocab_pairs(
        num_pairs, lexicon=lexicon, glosses=glosses, vocab_data=vocab_data,
    )
    if selected is None:
        if lexicon or glosses:
            return None
        # Last resort: built-in starter lexicon (genuine Latin->English).
        exercise = ColumnMatchExercise(nlp=nlp)
        exercise.prepare(num_pairs=num_pairs)
        return exercise

    exercise = ColumnMatchExercise(nlp=nlp, lexicon=selected, instruction=instruction)
    exercise.prepare(num_pairs=num_pairs)
    return exercise


def make_match_madness_exercise(
    vocab_data: VocabularyData | None = None,
    nlp: Any = None,
    num_pairs: int = 4,
    time_limit: float = 30.0,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
) -> MatchMadnessExercise | None:
    """Timed variant of :func:`make_vocab_exercise` — same sourcing/instructions."""
    selected, instruction = _select_vocab_pairs(
        num_pairs, lexicon=lexicon, glosses=glosses, vocab_data=vocab_data,
    )
    if selected is None:
        if lexicon or glosses:
            return None
        exercise = MatchMadnessExercise(nlp=nlp, time_limit=time_limit)
        exercise.prepare(num_pairs=num_pairs)
        return exercise

    exercise = MatchMadnessExercise(
        nlp=nlp, lexicon=selected, time_limit=time_limit, instruction=instruction,
    )
    exercise.prepare(num_pairs=num_pairs)
    return exercise


_MAX_PAIR_WORDS = 25    # the pair is found by reading: a longer sentence buries it
_MIN_PPMI = 3.0
# Relations that make two words one phrase. Coordinated words ("matrem et
# puerum") and clause links are not: any like word could stand in.
_PAIR_RELATIONS = frozenset({"amod", "nmod", "obj", "iobj", "nsubj", "obl", "advmod", "xcomp"})


def _link(a: Any, b: Any) -> str | None:
    """The relation between two tokens in a direct dependency (either is the
    other's head), or None."""
    def head_i(token: Any) -> Any:
        return getattr(getattr(token, "head", None), "i", None)

    if head_i(a) == b.i:
        return syn.base_dep(a)
    return syn.base_dep(b) if head_i(b) == a.i else None


def _linked(a: Any, b: Any) -> bool:
    return _link(a, b) is not None


def _collocates(vocab_data: VocabularyData, word: str, min_ppmi: float) -> set[str]:
    """Every collocate of ``word`` at or over ``min_ppmi``, as comparison keys."""
    return {fold(w) for w, score in vocab_data.get_collocates(word.lower(), n=10**6) if score >= min_ppmi}


def _agree(a: Any, b: Any) -> bool:
    """Case, number and gender agree wherever both tokens carry them."""
    fa, fb = syn.feats(a), syn.feats(b)
    return all(fa[k] == fb[k] for k in ("Case", "Number", "Gender") if k in fa and k in fb)


def _collocation_pairs(
    doc: Any,
    vocab_data: VocabularyData,
    min_ppmi: float = _MIN_PPMI,
) -> list[tuple[int, int, float]]:
    """The sentence's sound collocation pairs ``(idx_a, idx_b, ppmi)``, the
    strongest first.

    Corpus PPMI alone pairs words that merely share a sentence, so a pair
    must also be one phrase: the two tokens stand in a direct dependency of
    a phrase-making kind (``_PAIR_RELATIONS``; no parse, no pair) and an
    adjective agrees with its noun.
    Neither word is capitalized or part of a name, neither form occurs twice,
    and the sentence passes the gate at ``_MAX_PAIR_WORDS`` words.
    """
    if not sentence_ok(doc, max_words=_MAX_PAIR_WORDS):
        return []
    tokens = list(doc)
    count: dict[str, int] = {}
    for token in tokens:
        key = fold(str(token.text))
        count[key] = count.get(key, 0) + 1
    content = [
        t for t in tokens
        if t.pos_ in _CONTENT_POS and len(t.text) >= _MIN_CHARS and t.text.isalpha()
        and not t.text[:1].isupper() and not _in_entity(t) and count[fold(t.text)] == 1
        and not dsp.in_compound(tokens, t.i)
    ]
    pairs: list[tuple[int, int, float]] = []
    for n, tok_a in enumerate(content):
        collocates = dict(vocab_data.get_collocates(tok_a.text.lower(), n=50))
        for tok_b in content[n + 1:]:
            ppmi = collocates.get(tok_b.text.lower(), 0.0)
            if ppmi < min_ppmi or _link(tok_a, tok_b) not in _PAIR_RELATIONS:
                continue
            if {tok_a.pos_, tok_b.pos_} == {"ADJ", "NOUN"} and not _agree(tok_a, tok_b):
                continue
            pairs.append((tok_a.i, tok_b.i, ppmi))
    return sorted(pairs, key=lambda p: -p[2])


def select_collocation_pair(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData,
    min_ppmi: float = _MIN_PPMI,
) -> tuple[int, int, float] | None:
    """Find two content-word tokens in a sentence that are collocates.

    Returns the strongest sound pair (see :func:`_collocation_pairs`) as
    ``(idx_a, idx_b, ppmi_score)``, or None if the sentence has none.
    """
    pairs = _collocation_pairs(nlp(sentence), vocab_data, min_ppmi)
    return pairs[0] if pairs else None


def make_semantic_pair_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData,
    passage_tokens: list[dict[str, Any]] | None = None,
    orthography: Any = None,
) -> SemanticPairClozeExercise | None:
    """Create a prepared SemanticPairClozeExercise, or None if unsuitable.

    Blanks both words of a collocation pair. Each blank's three wrong options
    are words in the same paradigm cell as its answer
    (:func:`_cell_distractors`; ``passage_tokens`` is the passage's
    :func:`passage_pool`), never the other blank's word and never a
    collocate of anything offered for the other blank: grammar cannot pick
    the answer and only one combination pairs ("superiore nocte", not also
    "publica re"). A pair that cannot get three per blank is passed over.
    """
    doc = nlp(sentence)
    for idx_a, idx_b, ppmi in _collocation_pairs(doc, vocab_data):
        options: list[list[str]] = []
        for token, partner in ((doc[idx_a], doc[idx_b]), (doc[idx_b], doc[idx_a])):
            # What is on offer for the other blank: its answer, and its
            # wrong options once they are chosen.
            across = options[0] if options else [dsp.surface(partner)]
            pairs_too: set[str] = set().union(*(_collocates(vocab_data, w, _MIN_PPMI) for w in across))
            distractors = _cell_distractors(
                doc, token, passage_tokens, vocab_data=vocab_data, orthography=orthography,
                other_lemmas=(str(partner.lemma_),), reject=lambda form: fold(form) in pairs_too,
            )
            if len(distractors) < 3:
                break
            options.append([dsp.surface(token), *distractors])
        if len(options) < 2:
            continue
        exercise = SemanticPairClozeExercise(nlp=nlp)
        exercise.prepare(
            sentence=sentence,
            target_a_idx=idx_a,
            target_b_idx=idx_b,
            options_a=options[0],
            options_b=options[1],
            ppmi_score=ppmi,
        )
        return exercise
    return None


def make_collocation_pair_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: Any = None,
    passage_tokens: list[dict[str, Any]] | None = None,
) -> Any:
    """Blank both words of a collocation the substrate marks (``doc.collocations``).

    Each blank's distractors are passage words with the same part of speech,
    case and number but another lemma, so only the pairing decides. None
    when the sentence carries no usable mark or a blank gets no distractor.
    """
    from latincy_learn.exercises.collocation_pair import CollocationPairExercise
    from latincy_learn.text import fold

    doc = nlp(sentence)
    marks = [m for m in (getattr(doc, "collocations", None) or []) if len(m.get("indices", [])) == 2]
    random.shuffle(marks)
    pool = passage_tokens or []
    for mark in marks:
        a, b = mark["indices"]
        if not (doc[a].text.isalpha() and doc[b].text.isalpha()):
            continue

        in_sentence = {fold(t.text) for t in doc}

        def distractors(tok: Any) -> list[str]:
            f = tok.morph.to_dict()
            seen = set(in_sentence)       # a word the learner can see is no distractor
            out = []
            for cand in pool:
                cf = cand.get("feats", {})
                if (cand.get("pos") != tok.pos_ or str(cand.get("lemma", "")).lower() == tok.lemma_.lower()
                        or any(cf.get(k) != f.get(k) for k in ("Case", "Number") if f.get(k))):
                    continue
                if fold(cand["text"]) not in seen:
                    seen.add(fold(cand["text"]))
                    out.append(cand["text"])
            random.shuffle(out)
            return out[:3]

        dist_a, dist_b = distractors(doc[a]), distractors(doc[b])
        if not dist_a or not dist_b:
            continue
        exercise = CollocationPairExercise(nlp=nlp)
        exercise.prepare(
            sentence=sentence, target_a_idx=a, target_b_idx=b,
            options_a=[dsp.surface(doc[a])] + dist_a, options_b=[dsp.surface(doc[b])] + dist_b,
            ppmi_score=float(mark.get("ppmi") or 0.0), canonical=mark.get("canonical", ""),
            definition=mark.get("definition", ""), kind=mark.get("kind", ""),
        )
        return exercise
    return None


_MAX_GLOSS_CHARS = 60    # the gloss stands inside the sentence, in the word's place
# A gloss that points at another entry (or heads a list: "especially:")
# instead of giving a meaning.
_CROSS_REFERENCE = re.compile(r"\b(?:form|degree|inflection|spelling) of\b|^used\b|:$", re.IGNORECASE)


def _gloss_misfits(token: Any) -> bool:
    """Is the dictionary gloss of this token's lemma not the meaning of the
    form? An enclitic the lemmatizer left on (*Tantaene*), or a comparative
    / superlative filed under another stem (*minime* under *parum*, *maximi*
    under *magnus*: the gloss is the positive's). The model does not always
    tag Degree, so for adjectives and adverbs the changed stem is enough."""
    if _keeps_enclitic(token):
        return True
    form = fold(str(getattr(token, "text", "")))
    lemma = fold(str(getattr(token, "lemma_", "") or ""))
    graded = getattr(token, "pos_", "") in ("ADJ", "ADV") or syn.feats(token).get("Degree") in ("Cmp", "Sup")
    return graded and form[:3] != lemma[:3]


def _word_glosses(vocab_data: VocabularyData, token: Any) -> list[str]:
    """The word-list glosses fit to stand for ``token`` in a sentence.

    Only the record of the token's own part of speech (noun *furor*, not the
    verb *furor*). Dropped: cross-references ("form of …", "superlative
    degree of …", "used …"), a
    gloss that names the lemma (it would give the answer), and whatever does
    not fit in ``_MAX_GLOSS_CHARS`` once parentheses are taken out.
    """
    lemma = str(getattr(token, "lemma_", "") or "")
    pos = _UPOS_TO_GLOSS_POS.get(getattr(token, "pos_", ""))
    found = vocab_data.get_glosses(lemma, pos=pos) or vocab_data.get_glosses(str(token.text), pos=pos)
    names_lemma = re.compile(rf"\b{re.escape(fold(lemma))}\b") if lemma else None
    out: list[str] = []
    for gloss in found:
        gloss = re.sub(r"\s*\([^)]*\)", "", str(gloss)).strip(" ,;")
        if not gloss or _CROSS_REFERENCE.search(gloss):
            continue
        if names_lemma is not None and names_lemma.search(fold(gloss)):
            continue
        if len(" / ".join([*out, gloss])) > _MAX_GLOSS_CHARS:
            continue
        out.append(gloss)
    return out


def make_translation_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    passage_glosses: dict[str, str] | None = None,
) -> FreeTranslationExercise | None:
    """Create a prepared FreeTranslationExercise, or None if unsuitable.

    Picks a content word that has an English gloss and replaces it with the
    gloss for the learner to translate back. Glosses come from the
passage's own gloss layer (``passage_glosses``: form -> short gloss, see
    :func:`passage_glosses`; a map built by that function says which forms
    have a gloss, and the token's own gloss is shown), else from
    ``vocab_data`` when given (see :func:`_word_glosses`), so the type works
    wherever its ``gloss`` layer exists. Never a name, nor a form the
    sentence has twice.
    """
    doc = nlp(sentence)
    tokens = list(doc)
    # Keys may be spelled as the model writes them or as the learner sees them.
    gloss_by_key = {fold(form): gloss for form, gloss in (passage_glosses or {}).items()}

    def _passage_word(token: Any) -> bool:
        """A word :func:`passage_glosses` would gloss (its filters, but for the cap)."""
        form = str(token.text)
        return (token.pos_ in _CONTENT_POS and form.isalpha() and len(form) >= _MIN_CHARS
                and not _is_name(tokens, _index(token)) and not _gloss_misfits(token))

    def _index(token: Any) -> int:
        i = getattr(token, "i", None)
        return i if isinstance(i, int) else next(k for k, t in enumerate(tokens) if t is token)

    def _glosses_for(token: Any) -> list[str]:
        raw = gloss_by_key.get(fold(str(token.text)), "")
        if isinstance(passage_glosses, PassageGlosses) and (raw or _passage_word(token)):
            # Keyed by form: the entry may be another word's (*furor*, verb
            # and noun). The token's own gloss, where it has one. The map
            # keeps only a sample of the passage (``max_pairs``), so a word
            # it would have taken but left out gets its own gloss too.
            raw = _short_gloss(_token_gloss(token)) or raw
        own = [g.strip() for g in raw.split(",") if g.strip()]
        if own or vocab_data is None:
            return own
        return _word_glosses(vocab_data, token)

    def _fit(token: Any) -> bool:
        # A gloss with the feature chips names one finite form; it cannot
        # tell a perfect infinitive or a participle from the present one.
        feats = syn.feats(token)
        if token.pos_ == "VERB" and not (feats.get("VerbForm", "Fin") == "Fin" and "Person" in feats):
            return False
        return not _gloss_misfits(token) and bool(_glosses_for(token))

    # Adverbs are welcome here: one form, so the gloss has one answer.
    order = _weighted_order([
        (i, weight) for i, weight in _blank_candidates(doc, vocab_data, adverbs=True)
        if _fit(doc[i])
    ])
    if not order:
        return None
    target = doc[order[0]]

    exercise = FreeTranslationExercise(nlp=nlp)
    exercise.prepare(
        sentence=sentence,
        target_idx=order[0],
        glosses=_glosses_for(target),
        target_lemma=target.lemma_,
    )
    return exercise


def _parse_gave_up(doc: Any) -> bool:
    """An ``orphan`` is the parser giving up on a clause ("regina deum tot
    uoluere casus": *regina* comes back vocative, *deum* accusative). The
    tags of such a sentence are not to be an answer key."""
    return any(syn.base_dep(token) == "orphan" for token in doc)


def _parse_is_sound(token: Any) -> bool:
    """Cheap checks that the tagger's parse of ``token`` can be an answer key.

    False where the tags contradict the syntax or the lexicon: a subject of
    a finite verb that is not nominative; a noun's modifier in the
    nominative or accusative with no preposition (*regina deum*: genitive
    plural, tagged accusative); an attributive adjective that disagrees with
    its noun; a noun whose gender latincy-lexicon denies
    (*poetis* feminine); a finite verb form with two readings in the lexicon
    (*conuocaueris*: perfect subjunctive or future perfect). Each check needs
    its layer (syntax, latincy-lexicon) and passes without it.
    """
    feats = syn.feats(token)
    pos = getattr(token, "pos_", "")
    head = getattr(token, "head", None)
    if isinstance(getattr(head, "i", None), int) and head.i != token.i:
        relation = syn.base_dep(token)
        if relation == "nsubj" and feats.get("Case", "Nom") != "Nom":
            # An accusative subject belongs to an infinitive (or a participle
            # with esse left out); under a finite verb it is a wrong tag.
            verbal = [head, *(c for c in syn.children(head) if syn.base_dep(c) in ("cop", "aux"))]
            if not any(syn.feats(v).get("VerbForm") in ("Inf", "Part", "Gdv") for v in verbal):
                findings.record(token, "feats", "subject_not_nominative", {"head": dsp.surface(head)})
                return False
        if (relation == "nmod" and pos in ("NOUN", "PROPN") and feats.get("Case") in ("Nom", "Acc")
                and not syn.has_case_marker(token)):
            findings.record(token, "feats", "noun_modifier_in_nom_or_acc", {"head": dsp.surface(head)})
            return False
        if relation == "amod" and pos == "ADJ" and getattr(head, "pos_", "") in syn.NOMINAL_POS:
            if not _agree(token, head):
                findings.record(token, "feats", "adjective_disagrees_with_head",
                                {"head": dsp.surface(head), "head_feats": syn.feats(head)})
                return False
    form, lemma = str(getattr(token, "text", "")), str(getattr(token, "lemma_", "") or "")
    if pos == "NOUN" and feats.get("Gender"):
        genders = {f.get("Gender") for _, f in _lx.paradigm(lemma, "NOUN", attested=form)} - {None}
        if genders and feats["Gender"] not in genders and not ("Com" in genders and feats["Gender"] != "Neut"):
            findings.record(token, "feats", "gender_not_in_lexicon", {"lexicon": sorted(genders)})
            return False
    if pos == "VERB" and feats.get("VerbForm", "Fin") == "Fin" and "Person" in feats:
        readings = {
            tuple(sorted(f.items())) for w, f in _lx.paradigm(lemma, "VERB", attested=form)
            if f.get("VerbForm") == "Fin" and fold(w) == fold(form)
        }
        if len(readings) > 1:
            findings.record(token, "feats", "two_finite_readings_in_lexicon",
                            {"readings": [dict(r) for r in sorted(readings)]})
            return False
    return True


def make_morph_parse_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    verb_forms: tuple[str, ...] = ("Fin",),
) -> MorphParseExercise | None:
    """Create a prepared MorphParseExercise, or None if no suitable target.

    Picks a content token that carries quizable morphology (Case/Number/Tense/
    ...). Pure projection of the tagger output — no extra NLP. A token whose
    tags fail :func:`_parse_is_sound` is not asked about.

    A verbal target must have one of ``verb_forms``: the VerbForm is the
    question's prior (never a row), and the plain parse presumes a finite
    verb. Pass e.g. ``("Inf",)`` or ``("Gdv",)`` for a parse that takes
    another form as given. Tokens without a VerbForm are unaffected.
    """
    doc = nlp(sentence)
    if _parse_gave_up(doc):
        return None

    def _has_quizable_morph(token: Any) -> bool:
        morph = token.morph.to_dict()
        if morph.get("VerbForm", verb_forms[0]) not in verb_forms:
            return False
        if not any(f in morph and f in MORPH_VALUES for f in QUIZ_FEATURES):
            return False
        return _parse_is_sound(token)

    # Proper nouns are welcome here — parsing "Perseum" (Acc) is a fine drill,
    # and the salience entity-boost makes named anchors preferred targets.
    target_idx = select_salient_target(
        doc, allow_propn=True, predicate=_has_quizable_morph
    )
    if target_idx is None:
        return None

    exercise = MorphParseExercise(nlp=nlp)
    exercise.prepare(sentence=sentence, target_idx=target_idx)
    # Guard against tokens whose quizable feature set turned out empty.
    if not exercise._expected:
        return None
    return exercise


# Case-bearing POS eligible as double-cloze blanks (PROPN welcome: "Perseum" vs
# "Perseus" is exactly the contrast this drill teaches).
_CASE_POS = _CONTENT_POS | {"PROPN"}

# Blanks whose other case forms can be listed: participles (VERB) would need
# two paradigms, adverbs have none.
_DOUBLE_POS = frozenset({"NOUN", "PROPN", "ADJ"})
_CASES = ("Nom", "Gen", "Dat", "Acc", "Abl")
# After these both the accusative and the ablative make a sentence.
_TWO_CASE_PREPOSITIONS = frozenset({"in", "sub", "super", "subter"})


def passage_pos_by_lemma(nlp: Any, text: str | list[str]) -> dict[str, str]:
    """``lemma (lower) -> UPOS`` for the passage's content words (first seen).
    ``text`` may be the list of sentence strings to read."""
    out: dict[str, str] = {}
    for tokens in _passage_docs(nlp, text):
        for token in tokens:
            if token.pos_ in _CONTENT_POS and token.lemma_:
                out.setdefault(str(token.lemma_).lower(), token.pos_)
    return out


def passage_forms_by_lemma(nlp: Any, text: str | list[str]) -> dict[str, list[str]]:
    """Map each lemma in the text to the distinct inflected forms it appears in.

    The inverse of :func:`passage_lexicon`: ``{"puer": ["puer", "puerum"]}``.
    This is the passage-local option pool for form-contrast drills — every
    option is a form the learner has actually met in this text, spelled as
    it is shown (see :func:`_list_form`). ``text`` may be the list of
    sentence strings to read.
    """
    out: dict[str, list[str]] = {}
    for tokens in _passage_docs(nlp, text):
        for i, token in enumerate(tokens):
            if token.pos_ not in _CASE_POS:
                continue
            form, lemma = str(token.text), token.lemma_
            if not (form.isalpha() and len(form) >= _MIN_CHARS and lemma) or _keeps_enclitic(token):
                continue    # *vellemne*: no word of its own lemma to offer
            forms = out.setdefault(lemma.lower(), [])
            if fold(form) not in {fold(f) for f in forms}:
                forms.append(_list_form(tokens, i))
    return out


def _other_case_forms(
    doc: Any,
    token: Any,
    pool: list[dict[str, Any]] | None,
    orthography: Any = None,
) -> list[str]:
    """Up to three forms of the token's own lemma in other cases (same
    number; same gender for an adjective): the wrong options of its blank.

    Forms the passage has come first, then latincy-lexicon's (only for a
    lemma whose passage form it regenerates). After *in*, *sub*, *super*
    the accusative and the ablative both make a sentence, so the other of
    the two is not offered against the answer.
    """
    tokens = list(doc)
    feats = _lx.canonical(syn.feats(token))
    pos, case, number = token.pos_, feats.get("Case"), feats.get("Number")
    answer, lemma = dsp.surface(token), str(token.lemma_)
    orth = orthography if orthography is not None else _lx.Orthography(dsp.sentence_text(tokens))

    governors = [str(getattr(c, "lemma_", "")).lower() for c in syn.children(token) if syn.base_dep(c) == "case"]
    before = [str(t.text).lower() for t in tokens[:token.i] if _is_word(str(t.text))][-1:]
    two_way = _TWO_CASE_PREPOSITIONS & set(governors + before)
    blocked = {case, {"Acc": "Abl", "Abl": "Acc"}.get(case or "") if two_way else None}

    found: list[tuple[str, str]] = []       # (form, its case), passage forms first
    right = {fold(answer)}                  # spellings that are (also) a right answer
    for entry in pool or []:
        f = entry["feats"]
        if (fold(entry["lemma"]) == fold(lemma) and entry["pos"] in _DOUBLE_POS and f.get("Number") == number
                and f.get("Case") and (pos != "ADJ" or f.get("Gender") == feats.get("Gender"))):
            found.append((entry["text"], f["Case"]))
    if _lx.available():
        own = {k: feats[k] for k in _CELL_KEYS[pos] if feats.get(k)}
        if pos == "ADJ":
            own["Degree"] = feats.get("Degree", "Pos")
        if fold(answer) in {fold(f) for f in _lx.inflect(lemma, pos, own, attested=answer)}:
            for other in _CASES:
                forms = _lx.inflect(lemma, pos, {**own, "Case": other}, attested=answer)
                found += [(form, other) for form in forms[:1]]
            # A right case in the other number fits the blank as well
            # ("in senatus": accusative plural).
            for right_case in blocked - {None}:
                for any_number in ("Sing", "Plur"):
                    right |= {fold(orth.apply(f)) for f in _lx.inflect(
                        lemma, pos, {**own, "Case": right_case, "Number": any_number}, attested=answer)}
    # Syncretism: a spelling shared with a blocked case is blocked too
    # ("partibus" is dative and ablative).
    right |= {fold(orth.apply(form)) for form, form_case in found if form_case in blocked}
    out: list[str] = []
    for form, _ in found:
        form = _like(answer, orth.apply(form))
        if form.isalpha() and fold(form) not in right:
            right.add(fold(form))
            out.append(form)
    return out[:3]


def make_double_cloze_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    passage_tokens: list[dict[str, Any]] | None = None,
    orthography: Any = None,
) -> DoubleClozeExercise | None:
    """Create a prepared DoubleClozeExercise contrasting two Cases, or None.

    Blanks two nouns, names or adjectives in *different* cases (same number
    preferred). Each blank is offered forms of its own lemma only
    (:func:`_other_case_forms`; ``passage_tokens`` is the passage's
    :func:`passage_pool`), so the two answers cannot be swapped, and a blank
    with fewer than three options is not made. Two forms of one lemma, two
    neighbors and a head with its dependent are not paired: there the second
    blank gives the first away or both orders are right.
    """
    doc = nlp(sentence)
    tokens = list(doc)
    if _parse_gave_up(doc):
        return None
    count: dict[str, int] = {}
    for token in tokens:
        key = fold(str(token.text))
        count[key] = count.get(key, 0) + 1
    candidates: list[Any] = []
    for token in tokens:
        if token.pos_ not in _DOUBLE_POS or not token.morph.to_dict().get("Case"):
            continue
        if count[fold(str(token.text))] > 1 or not _parse_is_sound(token):
            continue    # the card stands on the tagged case
        if dsp.in_compound(tokens, token.i):
            continue
        if salience(token, vocab_data=vocab_data, allow_propn=True) > 0:
            candidates.append(token)

    def case(token: Any) -> str:
        return token.morph.to_dict().get("Case", "")

    def number(token: Any) -> str:
        return token.morph.to_dict().get("Number", "")

    pairs = [
        (a, b) for n, a in enumerate(candidates) for b in candidates[n + 1:]
        if case(a) != case(b) and fold(str(a.lemma_)) != fold(str(b.lemma_))
        and abs(a.i - b.i) > 1 and not _linked(a, b)
    ]
    random.shuffle(pairs)
    pairs.sort(key=lambda pair: number(pair[0]) == number(pair[1]), reverse=True)

    wrong: dict[int, list[str]] = {}
    for tok_a, tok_b in pairs:
        for token in (tok_a, tok_b):
            if token.i not in wrong:
                wrong[token.i] = _other_case_forms(doc, token, passage_tokens, orthography)
        if len(wrong[tok_a.i]) < 2 or len(wrong[tok_b.i]) < 2:
            continue
        options_a = [dsp.surface(tok_a), *wrong[tok_a.i]]
        options_b = [dsp.surface(tok_b), *wrong[tok_b.i]]
        random.shuffle(options_a)
        random.shuffle(options_b)
        exercise = DoubleClozeExercise(nlp=nlp)
        exercise.prepare(
            sentence=sentence,
            target_indices=(tok_a.i, tok_b.i),
            options_a=options_a,
            options_b=options_b,
            contrast_feature="Case",
        )
        return exercise
    return None


def _relation_pairs(doc: Any, relation: str) -> list[tuple[int, int]]:
    """``(prompt_index, answer_index)`` pairs exhibiting ``relation`` in ``doc``.

    - ``nsubj`` / ``obj`` / ``iobj``: prompt = the verb, answer = its dependent
    - ``amod``: prompt = the adjective, answer = the noun it modifies
    - ``nmod``: prompt = a noun, answer = its genitive modifier ("whose?")
    - ``acl:relcl``: prompt = a relative pronoun, answer = its antecedent
    """
    pairs: list[tuple[int, int]] = []
    if syn.has_orphan(doc):
        return pairs
    for token in doc:
        if relation in ("nsubj", "obj", "iobj"):
            if getattr(token, "pos_", "") not in syn.VERBAL_POS:
                continue
            kids = [c for c in syn.children(token) if syn.base_dep(c) == relation and not syn.is_punct(c)]
            # Two "subjects" on one verb is the parser filing a predicate
            # nominative as a second subject ("avus eius Acrisius
            # appellabatur"): which one is the subject is then a guess, so
            # the verb is not asked about. Two objects are both objects.
            # One arc the morphology does not bear out drops the verb: its
            # siblings are offered as equally right answers.
            if (kids and not (relation == "nsubj" and len(kids) > 1)
                    and all(syn.plausible(relation, k, token) for k in kids)):
                pairs.append((token.i, kids[0].i))
        elif relation == "amod":
            head = getattr(token, "head", None)
            if (syn.base_dep(token) == "amod" and head is not None and head is not token
                    and syn.plausible("amod", token, head)):
                pairs.append((token.i, head.i))
        elif relation == "nmod":
            genitive = syn.genitive_modifier(token)
            if genitive is not None:
                pairs.append((token.i, genitive.i))
        elif relation == "acl:relcl":
            if not syn.is_relative(token):
                continue
            clause = getattr(token, "head", None)
            if clause is None or clause is token or syn.dep(clause) != "acl:relcl":
                continue
            antecedent = getattr(clause, "head", None)
            # Asked only where the clause's own head agrees with the pronoun.
            agreeing = syn.relative_antecedent(token, clause)
            if (antecedent is not None and antecedent is not clause
                    and agreeing is not None and agreeing.i == antecedent.i):
                pairs.append((token.i, antecedent.i))
    return [(p, a) for p, a in pairs if p != a]


_ARGUMENTS = ("nsubj", "obj", "iobj")


def _same_referent(token: Any) -> list[Any]:
    """Words that are the same answer as ``token``: other parts of its name
    (``flat``) and the nominals coordinated with it (``conj``: a noun or
    pronoun in the same case, not a second verb the parser hung there)."""
    out: list[Any] = []
    case = syn.feats(token).get("Case")
    for child in syn.children(token):
        if syn.is_punct(child):
            continue
        rel = syn.base_dep(child)
        if rel == "conj" and (getattr(child, "pos_", "") not in syn.NOMINAL_POS
                              or (case and syn.feats(child).get("Case", case) != case)):
            continue
        if rel in ("flat", "conj"):
            out.append(child)
            out.extend(_same_referent(child))
    return out


def dep_click_alternatives(doc: Any, relation: str, prompt_idx: int, answer_idx: int) -> tuple[list[int], list[int]]:
    """``(also, near)`` token indices for a subject / object question.

    ``also`` are as right as the answer: the rest of a name ("Gaius
    *Iulius*"), a coordinated argument ("Marcus et *Iulia*"), a second
    object. ``near`` name the right referent in the wrong role: an appositive
    of the answer ("Perseus, *filius* Iovis") and, for a subject, a predicate
    nominal agreeing with it ("avus … *Acrisius* appellabatur"). Other
    relations have neither.
    """
    if relation not in _ARGUMENTS:
        return [], []
    answer, prompt = doc[answer_idx], doc[prompt_idx]
    also = _same_referent(answer)
    for sibling in syn.children(prompt):
        if (sibling is not answer and syn.base_dep(sibling) == relation and not syn.is_punct(sibling)
                and syn.plausible(relation, sibling, prompt)):
            also += [sibling, *_same_referent(sibling)]
    near: list[Any] = []
    for word in [answer, *also]:
        for child in syn.children(word):
            if syn.base_dep(child) == "appos" and not syn.is_punct(child):
                near += [child, *_same_referent(child)]
    if relation == "nsubj":
        case = syn.feats(answer).get("Case")
        for child in syn.children(prompt):
            if (syn.base_dep(child) == "xcomp" and case and syn.feats(child).get("Case") == case
                    and getattr(child, "pos_", "") in syn.NOMINAL_POS | {"ADJ"}):
                near += [child, *_same_referent(child)]
    taken = {prompt_idx, answer_idx}
    also_i = [i for i in dict.fromkeys(t.i for t in also) if i not in taken]
    near_i = [i for i in dict.fromkeys(t.i for t in near) if i not in taken and i not in also_i]
    return also_i, near_i


def make_dep_click_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    relations: tuple[str, ...] | None = None,
) -> DependencyClickExercise | None:
    """Create a prepared DependencyClickExercise, or None if no relation found.

    Collects every relation in ``relations`` (default :data:`RELATIONS`) that
    the sentence exhibits — subject, object, indirect object, modified noun,
    genitive possessor, relative antecedent (D'Ooge §47's "point out the
    direct and indirect objects and the genitive of the possessor") — picks
    one at random, then a prompt by salience. Pure projection of the syntax
    layer.
    """
    doc = nlp(sentence)
    found = {r: _relation_pairs(doc, r) for r in (relations or RELATIONS)}
    present = [r for r, pairs in found.items() if pairs]
    if not present:
        return None
    relation = random.choice(present)
    candidates = found[relation]
    weights = [
        max(salience(doc[p], vocab_data=vocab_data, allow_propn=True), 0.05)
        for p, _ in candidates
    ]
    prompt_idx, answer_idx = random.choices(candidates, weights=weights, k=1)[0]
    exercise = DependencyClickExercise(nlp=nlp)
    also, near = dep_click_alternatives(doc, relation, prompt_idx, answer_idx)
    exercise.prepare(
        sentence=sentence, prompt_idx=prompt_idx,
        answer_idx=answer_idx, relation=relation, also=also, near=near,
    )
    return exercise


def _entity_spans(doc: Any) -> list[tuple[int, int, str]]:
    """``(start, end, type)`` per entity span, from per-token IOB tags."""
    spans: list[tuple[int, int, str]] = []
    cur: list[Any] | None = None
    for token in doc:
        iob = getattr(token, "ent_iob_", "")
        etype = getattr(token, "ent_type_", "")
        if not isinstance(iob, str) or not isinstance(etype, str):
            iob, etype = "O", ""
        if iob == "B" and etype:
            if cur:
                spans.append((cur[0], cur[1], cur[2]))
            cur = [token.i, token.i + 1, etype]
        elif iob == "I" and cur and etype == cur[2]:
            cur[1] = token.i + 1
        else:
            if cur:
                spans.append((cur[0], cur[1], cur[2]))
            cur = None
    if cur:
        spans.append((cur[0], cur[1], cur[2]))
    return spans


def _token_gloss(token: Any) -> str:
    """latincy-lexicon's gloss for a spaCy token; "" on any other kind of doc.

    The entry of the token's lemma and part of speech comes first
    (:func:`latincy_learn.data.lexicon.gloss`); the pipe's ``token._.gloss``,
    which glosses the top parse of the form whatever its lemma (*iam* as a
    form of *eo*), only where that finds none.
    """
    try:
        if not token.has_extension("gloss"):
            return ""
        gloss = _lx.gloss(str(token.lemma_), str(token.pos_), str(token.text)) or token._.gloss
    except Exception:
        return ""
    return gloss if isinstance(gloss, str) else ""


def _name_spans(doc: Any) -> list[tuple[int, int, str]]:
    """The entity spans that are names fit for a who-is-who card.

    NER also tags sentence-initial common words (*Comprehendit*, *Urbs*,
    *Ille*; *Tranquillum*, which the lexicon glosses "calm weather") and
    ethnic adjectives (*Tyrias*, *Tiberina*). So: no span that starts with
    an adjective; a sentence-initial span must start with a PROPN the
    lexicon does not gloss as a common word (a name's gloss is capitalized:
    "Gaul"); and a bare initial ("P.") is no name to choose.
    """
    tokens = list(doc)
    out: list[tuple[int, int, str]] = []
    for start, end, etype in _entity_spans(doc):
        first = tokens[start]
        pos = getattr(first, "pos_", "")
        if pos == "ADJ":
            continue
        if _sentence_initial(tokens, start) and (pos != "PROPN" or _token_gloss(first)[:1].islower()):
            continue
        if dsp.in_compound(tokens, start) or dsp.in_compound(tokens, end - 1):
            continue    # "Laviniaque": the gap would fall inside a written word
        words = [str(t.text) for t in tokens[start:end]]
        if not all(w.replace(".", "").isalpha() for w in words):
            continue
        if not any(w.isalpha() and len(w) >= _MIN_CHARS for w in words):
            continue
        out.append((start, end, etype))
    return out


def _same_name(a: dict[str, str], b: dict[str, str]) -> bool:
    """Two mentions of one name: the same lemma, or forms that differ only
    in their ending (the lemmatizer is unsure of names: *Polydectes* and
    *Polydectis* come back under two lemmas)."""
    if a.get("lemma") and str(a["lemma"]).lower() == str(b.get("lemma", "")).lower():
        return True
    x, y = fold(a["text"]), fold(b["text"])
    shared = 0
    while shared < min(len(x), len(y)) and x[shared] == y[shared]:
        shared += 1
    return shared >= max(4, min(len(x), len(y)) - 2)


def _entities_in(docs: list[Any], kb: dict[str, dict[str, Any]] | None = None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for doc in docs:
        tokens = list(doc)
        for start, end, etype in _name_spans(doc):
            toks = tokens[start:end]
            mention = " ".join(dsp.surface(t) for t in toks)
            if mention.lower() in seen:
                continue
            seen.add(mention.lower())
            first = toks[0]
            lemma = str(getattr(first, "lemma_", "") or "")
            out.append({
                "text": mention,
                "type": etype,
                "case": first.morph.to_dict().get("Case", ""),
                "lemma": lemma,
                "description": describe(kb, mention, " ".join(str(t.text) for t in toks), lemma),
            })
    return out


def passage_entities(
    nlp: Any,
    text: str,
    kb: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Distinct name mentions in the text: ``{text, type, case, lemma, description}``.

    The passage-local name pool for who-is-who drills (only the spans
    :func:`_name_spans` keeps). ``case`` is the first token's Case (so
    distractors can match the gapped form's case), ``lemma`` the first
    token's lemma (so two forms of one name are recognized as one),
    ``description`` a one-liner from the optional KB (see ``data/kb.py``).
    """
    return _entities_in([nlp(text)], kb)


def make_who_is_who_exercise(
    nlp: Any,
    sentence: str,
    vocab_data: VocabularyData | None = None,
    entity_pool: list[dict[str, str]] | None = None,
) -> WhoIsWhoExercise | None:
    """Create a prepared WhoIsWhoExercise, or None if the passage can't support one.

    Gaps one name in the sentence and offers the passage's other names of
    the *same entity type* as distractors (same Case preferred), one form
    per name: never another form of the answer (*Catilinam* against
    *Catilina*) and never a name the sentence shows. A name the sentence has
    twice is not gapped. Strict: with fewer than two other same-type names
    in the passage, no exercise is made — a people-vs-places menu would not
    test who is who.
    """
    doc = nlp(sentence)
    tokens = list(doc)
    spans = _name_spans(doc)
    if not spans:
        return None
    pool = entity_pool if entity_pool is not None else passage_entities(nlp, sentence)

    def mention(start: int, end: int) -> dict[str, str]:
        return {"text": " ".join(dsp.surface(t) for t in tokens[start:end]),
                "lemma": str(getattr(tokens[start], "lemma_", "") or "")}

    # Every name the sentence shows, whatever NER made of it.
    shown = [(s, mention(s, e)) for s, e, _ in _entity_spans(doc)]
    shown += [(t.i, mention(t.i, t.i + 1)) for t in tokens
              if str(t.text)[:1].isupper() and str(t.text).isalpha() and len(str(t.text)) >= _MIN_CHARS]

    order = _weighted_order([
        (span, max(salience(tokens[span[0]], vocab_data=vocab_data, allow_propn=True), 0.05))
        for span in spans
    ])
    for start, end, etype in order:
        target = mention(start, end)
        others = [m for s, m in shown if not start <= s < end]
        if any(_same_name(target, m) for m in others):
            continue
        target_case = tokens[start].morph.to_dict().get("Case", "")
        same_type = [
            e for e in pool
            if e["type"] == etype and not _same_name(e, target)
            and not any(_same_name(e, m) for m in others)
        ]
        random.shuffle(same_type)
        same_type.sort(key=lambda e: e.get("case", "") == target_case, reverse=True)
        distractors: list[dict[str, str]] = []
        for entry in same_type:
            if len(distractors) < 3 and not any(_same_name(entry, d) for d in distractors):
                distractors.append(entry)
        if len(distractors) < 2:
            continue

        options = [target["text"]] + [e["text"] for e in distractors]
        random.shuffle(options)
        lemmas = {target["text"]: target["lemma"]}
        lemmas.update({e["text"]: e["lemma"] for e in distractors})
        description = next(
            (e.get("description", "") for e in pool if e["text"].lower() == target["text"].lower()), "",
        )
        exercise = WhoIsWhoExercise(nlp=nlp)
        exercise.prepare(
            sentence=sentence, span=(start, end), options=options,
            ent_type=etype, description=description, lemmas=lemmas,
        )
        return exercise
    return None


# -- Embeddings: odd one out ---------------------------------------------------

_ODD_MIN_SIM = 0.45   # the three "together" words must be at least this close


def _word_vector(nlp: Any, word: str) -> list[float] | None:
    """The model's vector for ``word`` as floats, or None (no vocab / unknown)."""
    vocab = getattr(nlp, "vocab", None)
    if vocab is None:
        return None
    try:
        raw = vocab.get_vector(word)
        vec = [float(x) for x in raw]
    except Exception:
        return None
    return vec if vec and any(vec) else None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def make_odd_one_out_exercise(
    vocab_data: VocabularyData | None = None,
    nlp: Any = None,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
    forms_by_lemma: dict[str, list[str]] | None = None,
    pos_by_lemma: dict[str, str] | None = None,
    min_sim: float = _ODD_MIN_SIM,
) -> OddOneOutExercise | None:
    """Create a prepared OddOneOutExercise from the passage's lemmas, or None.

    Tries lemmas as the anchor in random order; the first that has two
    neighbors at cosine >= ``min_sim`` and a clearly farther lemma (below
    ``min_sim``) yields the drill: three together, one odd. Options are the
    surface forms the passage uses. Needs the model's vectors
    (``nlp.vocab.get_vector``); without them — the substrate path — None.

    With ``pos_by_lemma`` only nouns are grouped: vector neighborhoods of
    verbs, adjectives and adverbs follow their endings and their syntax, not
    a meaning a learner can name. Capitalized forms (names) are left out.
    """
    pool: dict[str, list[str]] = {}
    for lemma, forms in (forms_by_lemma or {}).items():
        pool[lemma] = list(forms)
    if lexicon and not pool:
        for form, lemma in lexicon.items():
            pool.setdefault(lemma.lower(), []).append(form)
    pool = {lemma: kept for lemma, forms in pool.items() if (kept := [f for f in forms if not f[:1].isupper()])}
    wanted = "NOUN" if pos_by_lemma else "*"
    vectors: dict[str, list[float]] = {}
    for lemma in pool:
        if len(lemma) >= _MIN_CHARS and lemma.isalpha():
            vec = _word_vector(nlp, lemma)
            if vec is not None:
                vectors[lemma] = vec
    if len(vectors) < 4:
        return None

    # Compare like with like: with ``pos_by_lemma`` the four words share a
    # part of speech, so the outsider is odd in meaning, not trivially in
    # word class (an adverb among nouns).
    groups: dict[str, list[str]] = {}
    for lemma in vectors:
        groups.setdefault((pos_by_lemma or {}).get(lemma, "*"), []).append(lemma)
    lemmas = list(vectors)
    random.shuffle(lemmas)
    for anchor in lemmas:
        if (pos_by_lemma or {}).get(anchor, "*") != wanted:
            continue
        group_lemmas = groups[wanted]
        if len(group_lemmas) < 4:
            continue
        sims = {
            other: _cosine(vectors[anchor], vectors[other])
            for other in group_lemmas if other != anchor
        }
        ranked = sorted(sims, key=sims.get, reverse=True)
        near = [l for l in ranked[:2] if sims[l] >= min_sim]
        if len(near) < 2:
            continue
        far = ranked[-1]
        if sims[far] >= min_sim:
            continue
        group = [anchor, *near, far]
        words = [pool[l][0] for l in group]
        random.shuffle(words)
        odd = pool[far][0]
        exercise = OddOneOutExercise(nlp=nlp)
        exercise.prepare(
            words=words, odd=odd, anchor=pool[anchor][0],
            sims={pool[l][0]: round(sims.get(l, 1.0), 3) for l in group},
        )
        return exercise
    return None


# -- The front door: plaintext -> exercises -----------------------------------
#
# latincy-learn's core abstraction, stated as one function:
#
#     generate_exercises(text) -> [Exercise]
#
# Given *any* plaintext Latin input, return exercises derived from that text.
# This is self-contained: it runs its own LatinCy analysis (segmentation +
# tagging via `nlp`) and derives every exercise from the input itself. It does
# not import or depend on any external annotation substrate (e.g. a reader's
# stamped JSON) — compatible in philosophy with such producers, coupled to none.
# `vocab_data` is optional enrichment (distractors, glosses), never the source
# of exercise content.

# Plaintext-derivable exercise types and the factory that projects each one from
# a single sentence string. Types needing parallel translations
# (tile_assembly, translation_match) require a different input contract and are
# intentionally excluded from the plaintext front door.
_SENTENCE_FACTORIES: dict[str, Any] = {
    "mc_cloze": make_cloze_exercise,
    "free_response": make_free_response_exercise,
    "semantic_pair": make_semantic_pair_exercise,
    "free_translation": make_translation_exercise,
    "morph_parse": make_morph_parse_exercise,
    "double_cloze": make_double_cloze_exercise,
    "dep_click": make_dep_click_exercise,
    "who_is_who": make_who_is_who_exercise,
}

# Passage-level types: derived from the lemmas the input text actually contains.
_PASSAGE_FACTORIES: dict[str, Any] = {
    "column_match": make_vocab_exercise,
    "match_madness": make_match_madness_exercise,
    "odd_one_out": make_odd_one_out_exercise,
}

ALL_TYPES: tuple[str, ...] = tuple(_SENTENCE_FACTORIES) + tuple(_PASSAGE_FACTORIES)


# -- Capability map: which annotation layers each type projects from ----------
#
# Every exercise type is a projection of one or more annotation layers. Given
# the layers an input actually carries (a spaCy Doc's components, or a viewer
# substrate's stamped layers), "can we generate type X?" is set containment.

# Exercise type name -> class (the class declares REQUIRED_LAYERS).
_TYPE_CLASS: dict[str, type[Exercise]] = {
    "mc_cloze": ClozeExercise,
    "free_response": FreeResponseClozeExercise,
    "semantic_pair": SemanticPairClozeExercise,
    "free_translation": FreeTranslationExercise,
    "morph_parse": MorphParseExercise,
    "double_cloze": DoubleClozeExercise,
    "dep_click": DependencyClickExercise,
    "who_is_who": WhoIsWhoExercise,
    "odd_one_out": OddOneOutExercise,
    "column_match": ColumnMatchExercise,
    "match_madness": MatchMadnessExercise,
    "tile_assembly": TileAssemblyExercise,
    "translation_match": TranslationMatchExercise,
}

# Substrate layer -> the stamping component that adds it (``None`` when
# no component can: learn-only pseudo-layers like vectors / ppmi / parallel).
LAYER_UNLOCK: dict[str, str | None] = {
    "morph": "nlp",
    "lemma": "nlp",
    "syntax": "parser",
    "entity": "ner",
    "gloss": "gloss",
    "wsd": "wsd",
    "collocation": "collocation",
    "vectors": None,
    "ppmi": None,
    "parallel": None,
    "lexicon": None,
}

# Pseudo-layers supplied by an installable resource rather than a viewer
# component: the skip report names the extra to install instead.
LAYER_INSTALL: dict[str, str] = {
    "lexicon": "latincy-learn[lexicon]",
}


def resource_layers() -> frozenset[str]:
    """Pseudo-layers available in this environment regardless of input.

    ``lexicon`` (inflection generation + principal parts) is present when
    latincy-lexicon is installed.
    """
    from latincy_learn.data import lexicon

    return frozenset({"lexicon"}) if lexicon.available() else frozenset()


def required_layers(type_name: str) -> frozenset[str]:
    """Layers ``type_name`` needs; empty for unknown names (nothing to check)."""
    cls = _TYPE_CLASS.get(type_name)
    return cls.REQUIRED_LAYERS if cls is not None else frozenset()


def available_types(
    requested: list[str] | tuple[str, ...],
    layers: Any,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Split ``requested`` into generatable types and a skip report.

    Returns ``(ok, skipped)`` where ``skipped`` maps each unavailable type to
    ``{"missing": [layer, ...], "unlock": component-or-None}`` — the viewer
    component that would stamp the first missing layer, so a build log can
    say exactly what to add to ``reader.toml``.
    """
    have = set(layers or ())
    ok: list[str] = []
    skipped: dict[str, dict[str, Any]] = {}
    for type_name in requested:
        missing = sorted(required_layers(type_name) - have)
        if missing:
            entry: dict[str, Any] = {"missing": missing, "unlock": LAYER_UNLOCK.get(missing[0])}
            install = next((LAYER_INSTALL[m] for m in missing if m in LAYER_INSTALL), None)
            if install:
                entry["install"] = install
            skipped[type_name] = entry
        else:
            ok.append(type_name)
    return ok, skipped

_MAX_PASSAGE_LEXICON = 24


def _spread(pairs: dict[str, str], n: int) -> dict[str, str]:
    """At most ``n`` of the pairs, taken evenly from the whole passage: the
    first ``n`` would make every vocabulary card out of its opening sentences."""
    items = list(pairs.items())
    if len(items) <= n:
        return pairs
    return dict(items[k * len(items) // n] for k in range(n))


def passage_lexicon(
    nlp: Any,
    text: str | list[str],
    max_pairs: int = _MAX_PASSAGE_LEXICON,
) -> dict[str, str]:
    """Build a form->lemma lexicon from the content words *in this text*.

    This is what keeps vocabulary drills "based on that plaintext": the pairs are
    the inflected forms the passage actually uses, mapped to their lemmas, rather
    than entries pulled from a global word list. Only morphologically interesting
    pairs (form != lemma) are kept. Forms are spelled as a word list shows
    them (:func:`_list_form`), lemmas in the passage's spelling. ``text`` may
    be the list of sentence strings to read.
    """
    pairs: dict[str, str] = {}
    for tokens in _passage_docs(nlp, text):
        for i, token in enumerate(tokens):
            if token.pos_ not in _CONTENT_POS:
                continue
            form, lemma = str(token.text), str(token.lemma_)
            if not (form.isalpha() and lemma.isalpha()):
                continue
            if len(form) < _MIN_CHARS or len(lemma) < _MIN_CHARS:
                continue
            if form.lower() == lemma.lower():
                continue
            pairs.setdefault(_list_form(tokens, i), dsp.spell_like(getattr(token, "doc", None), lemma))
    return _spread(pairs, max_pairs)


def ensure_whitakers(nlp: Any) -> bool:
    """Add latincy-lexicon's ``whitakers_words`` pipe if available (producer-side).

    Returns True if the pipe is present afterwards. Used to populate
    ``token._.gloss`` (English) and ``token._.lexicon`` (citation forms) so vocab
    and translation drills become genuinely Latin->English. No-op (returns False)
    if latincy-lexicon isn't installed.
    """
    try:
        if "whitakers_words" in nlp.pipe_names:
            return True
        import latincy_lexicon  # noqa: F401  (registers the factory)

        nlp.add_pipe("whitakers_words")
        return "whitakers_words" in nlp.pipe_names
    except Exception:
        return False


def _short_gloss(raw: str, max_senses: int = 3, max_chars: int = 48) -> str:
    """Trim a Whitaker gloss to a few senses for compact options.

    Senses end at ";" and ","; a "/" stays inside its sense ("he/she/it" and
    "of/belonging to" are one sense each). Only whole senses are kept, as
    many as fit ``max_chars``; a first sense too long by itself is cut at a
    word, and a sense that a comma cut out of its parenthesis ends the list.
    """
    senses = [s.strip() for s in re.split(r"[;,]", str(raw)) if s.strip()]
    if not senses:
        return str(raw).strip()
    out = senses[0]
    if out.count("(") != out.count(")"):
        out = out.split("(", 1)[0].strip() or out
    if len(out) > max_chars:
        return out[:max_chars + 1].rsplit(" ", 1)[0].rstrip(" ,;/-(")
    for sense in senses[1:max_senses]:
        if sense.count("(") != sense.count(")") or len(out) + 2 + len(sense) > max_chars:
            break
        out += ", " + sense
    return out


class PassageGlosses(dict):
    """A ``form -> gloss`` map that :func:`passage_glosses` read off the passage.

    Two words can share a form, so a generator that has the token takes the
    token's own gloss before this map's entry; a plain ``dict`` from a caller
    is taken as given.
    """


def passage_glosses(
    nlp: Any,
    text: str | list[str],
    max_pairs: int = _MAX_PASSAGE_LEXICON,
) -> dict[str, str]:
    """Build a ``form -> English gloss`` map from the text's own content words.

    On a doc with latincy-lexicon's ``whitakers_words`` pipe (call
    :func:`ensure_whitakers` first), each word gets the first sense of its
    lemma's dictionary entry, else the pipe's ``token._.gloss``
    (:func:`_token_gloss`). Returns ``{}`` if no glosses are
    available — callers then fall back to form->lemma drills. This is what makes
    vocabulary/translation drills real Latin->English rather than Latin->lemma.

    Left out, because the dictionary gloss is then not the word's meaning
    here: names (*Matrona*, the river, is glossed "wife"); a form with an
    enclitic the lemmatizer left on (*Tantaene*, lemma *tantaene*); a
    comparative or superlative glossed from another stem (*minime* under
    *parum*). At most ``max_pairs`` pairs, spread over the passage. Forms
    are spelled as a word list shows them (:func:`_list_form`); ``text``
    may be the list of sentence strings to read.
    """
    out: dict[str, str] = {}
    for tokens in _passage_docs(nlp, text):
        for i, token in enumerate(tokens):
            if token.pos_ not in _CONTENT_POS:
                continue
            form = str(token.text)
            if not form.isalpha() or len(form) < _MIN_CHARS or _is_name(tokens, i):
                continue
            if _gloss_misfits(token):
                continue
            gloss = _token_gloss(token)
            if gloss:
                out.setdefault(_list_form(tokens, i), _short_gloss(gloss))
    return PassageGlosses(_spread(out, max_pairs))


def _passage_dedupe_key(exercise: Any) -> Any:
    """Identity of a passage-level drill for de-duplication, or None (keep all)."""
    if isinstance(exercise, OddOneOutExercise):
        return frozenset(o.lower() for o in exercise._options)
    if hasattr(exercise, "_cells") and hasattr(exercise, "_lemma"):   # paradigm grids
        return (type(exercise).__name__, exercise._lemma, tuple(sorted(exercise._fixed.items())))
    return None


def _passes_gate(nlp: Any, sentence: str) -> bool:
    try:
        return sentence_ok(nlp(sentence))
    except Exception:
        return True   # a doc the gate cannot read is the factories' to judge


def _bracket_depth(text: str) -> int:
    return text.count("[") - text.count("]")


# A bracket that closes further on than this is two stray marks, not one
# editor's insertion (and a corpus bank hands the gate many passages as one
# list: an unclosed "[" in one work must not reach a "]" in another).
_MAX_BRACKET_SENTENCES = 8


def _usable_indices(nlp: Any, sentences: list[str]) -> list[int]:
    inside: set[int] = set()
    depth, opened = 0, -1
    for i, s in enumerate(sentences):
        if opened >= 0 and i - opened > _MAX_BRACKET_SENTENCES:
            depth, opened = 0, -1                     # never closed in reach: a stray "["
        if depth <= 0 and _bracket_depth(s) > 0:
            opened = i
        depth += _bracket_depth(s)
        if depth <= 0:
            if opened >= 0:
                inside.update(range(opened + 1, i))
            depth, opened = 0, -1                     # a stray "]" leaves no debt
    return [i for i, s in enumerate(sentences) if i not in inside and _passes_gate(nlp, s)]


def usable_sentences(nlp: Any, sentences: list[str]) -> list[str]:
    """The sentences that pass the sentence gate (:func:`sentence_ok`), in order.

    ``sentences`` is the passage in order: a sentence inside an editor's
    bracket that opens in an earlier sentence and closes in a later one (at
    most 8 sentences on) is left out too. A bracket not closed in that reach,
    or closed without being opened, is a stray mark: only its own sentence
    is left out.
    """
    return [sentences[i] for i in _usable_indices(nlp, sentences)]


# Types that ask for the whole sentence back (recall, tiles, questions,
# rewrites) need a sentence that stands alone, not a clause the segmenter
# split at a colon or semicolon.
_WHOLE_SENTENCE_TYPES = frozenset({"recall", "sentence_tiles", "wh_question", "relative_rewrite"})
_CLOSERS = "\"'\u201d\u2019\u00bb)]"


def _last_mark(text: str) -> str:
    """The sentence's last character, closing quotes and brackets aside."""
    return text.rstrip().rstrip(_CLOSERS).rstrip()[-1:]


def _first_word(doc: Any) -> Any:
    return next((t for t in doc if _is_word(str(getattr(t, "text", "")))), None)


def _is_relative(token: Any) -> bool:
    """A relative pronoun: ``PronType=Rel`` where the model sets it, else a
    pronoun or determiner of lemma *qui* (LatinCy sets no ``PronType``)."""
    if syn.feats(token).get("PronType") == "Rel":
        return True
    return (getattr(token, "pos_", "") in ("PRON", "DET")
            and fold(str(getattr(token, "lemma_", ""))) == "qui")


def _whole_indices(nlp: Any, sentences: list[str], usable: list[int]) -> list[int]:
    out: list[int] = []
    for i in usable:
        if _last_mark(sentences[i]) in (":", ","):
            continue
        if i and _last_mark(sentences[i - 1]) in (";", ":"):
            try:
                first = _first_word(nlp(sentences[i]))
            except Exception:
                first = None
            if first is not None and _is_relative(first):
                continue
        out.append(i)
    return out


def whole_sentences(nlp: Any, sentences: list[str]) -> list[str]:
    """Of the usable sentences (:func:`usable_sentences`), those that stand
    alone; ``sentences`` is the passage in order.

    Left out: a sentence ending on a colon or comma (what it introduces is in
    the next one: "… continentur:"); one that opens with a relative word after
    a sentence that ended on a semicolon or colon (its antecedent is there:
    "…; quam Iuno fertur …"). Closing quotes and brackets are looked past.
    """
    return [sentences[i] for i in _whole_indices(nlp, sentences, _usable_indices(nlp, sentences))]


def _segment(nlp: Any, text: str) -> list[str]:
    """Split plaintext into sentence strings, falling back to the whole text."""
    try:
        doc = nlp(text)
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        if sents:
            return sents
    except Exception:
        pass
    stripped = text.strip()
    return [stripped] if stripped else []


def generate_exercises_from_sentences(
    sentences: list[str],
    *,
    nlp: Any,
    vocab_data: VocabularyData | None = None,
    types: list[str] | None = None,
    count_per_type: int = 1,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
    shuffle: bool = False,
    kb: dict[str, dict[str, Any]] | None = None,
) -> list[Any]:
    """The shared dispatch engine: pre-segmented sentences -> exercises.

    Single source of truth for the type -> factory mapping. Both the plaintext
    front door (:func:`generate_exercises`) and corpus bank generation
    (:func:`latincy_learn.bank.generate_bank`) route through this.

    Args:
        sentences: Sentence strings to project exercises from.
        nlp: Loaded spaCy/LatinCy model.
        vocab_data: Optional enrichment (distractors/glosses).
        types: Exercise type names; defaults to ``ALL_TYPES``.
        count_per_type: Target exercises per type.
        lexicon: Optional explicit form->lemma map for passage/vocab types (e.g.
            adapted from latincy-vocab output). When omitted, a lexicon is
            derived from the sentences' own content words.
        shuffle: Shuffle a copy of ``sentences`` before walking them.
            Sentences that fail :func:`sentence_ok` (the sentence gate) are
            not handed to any sentence factory.
        kb: Optional entity knowledge base (``data.kb.load_kb``) for
            who-is-who hints.

    Returns:
        A list of prepared ``Exercise`` instances (possibly empty).
    """
    requested = list(types) if types else list(ALL_TYPES)
    sents = list(sentences)
    exercises: list[Any] = []

    # The sentence gate: what a factory would only make a bad card of is not
    # offered to it (passage-level pools still read the whole passage). Both
    # gates read the passage in order, so shuffling comes after them.
    usable_idx = _usable_indices(nlp, sents)
    whole_idx = (_whole_indices(nlp, sents, usable_idx)
                 if _WHOLE_SENTENCE_TYPES & set(requested) else [])
    if shuffle:
        random.shuffle(usable_idx)
        order = {i: n for n, i in enumerate(usable_idx)}
        whole_idx.sort(key=order.__getitem__)
    usable = [sents[i] for i in usable_idx]
    whole = [sents[i] for i in whole_idx]

    # Passage-level pools some sentence factories draw on, computed once per
    # passage (not per sentence) and passed as extra keyword arguments.
    extra_kwargs: dict[str, dict[str, Any]] = {}
    if usable and _POOL_TYPES & set(requested):
        # The blank types' options: the words of the usable sentences only.
        pool = passage_pool(nlp, usable)
        for t in _POOL_TYPES & set(requested):
            extra_kwargs[t] = {"passage_tokens": pool}
    # Passage-level pools read the usable sentences too: a merged or
    # bracketed sentence is no better ground for a word list than for a card.
    if usable and "odd_one_out" in requested:
        extra_kwargs["odd_one_out"] = {
            "forms_by_lemma": passage_forms_by_lemma(nlp, usable),
            "pos_by_lemma": passage_pos_by_lemma(nlp, usable),
        }
    if usable and ({"free_translation", "free_response"} & set(requested)):
        gl_pool = glosses or passage_glosses(nlp, usable)
        if "free_translation" in requested:
            extra_kwargs["free_translation"] = {"passage_glosses": gl_pool}
        if "free_response" in requested:
            # Cues take turns, lemma then gloss, where a gloss exists.
            extra_kwargs["free_response"] = {"passage_glosses": gl_pool,
                                             "cue_turns": CueTurns()}
    if sents and _ORTHOGRAPHY_TYPES & set(requested):
        from latincy_learn.data.lexicon import Orthography

        # The spelling the learner sees, not the model's u-only text.
        orth = Orthography(" ".join(dsp.sentence_text(nlp(s)) for s in sents))
        for t in _ORTHOGRAPHY_TYPES & set(requested):
            extra_kwargs.setdefault(t, {})["orthography"] = orth
    if usable and _PASSAGE_TOKEN_TYPES & set(requested):
        toks = _morph.passage_tokens(nlp, usable)
        for t in _PASSAGE_TOKEN_TYPES & set(requested):
            extra_kwargs.setdefault(t, {})["passage_tokens"] = toks
    if "who_is_who" in requested and usable:
        extra_kwargs["who_is_who"] = {
            "entity_pool": _entities_in([nlp(s) for s in usable], kb),
        }

    # Sentence-derived types: walk the sentences.
    for type_name in requested:
        factory = _SENTENCE_FACTORIES.get(type_name)
        if factory is None:
            continue
        made = 0
        for sentence in (whole if type_name in _WHOLE_SENTENCE_TYPES else usable):
            if made >= count_per_type:
                break
            try:
                ex = factory(nlp, sentence, vocab_data, **extra_kwargs.get(type_name, {}))
            except Exception:
                continue
            if ex is not None:
                exercises.append(ex)
                made += 1

    # Passage-derived vocabulary types: real Latin->English when glosses exist,
    # else honest form->lemma. Only emitted when there is content to draw on.
    passage_types = [t for t in requested if t in _PASSAGE_FACTORIES]
    if passage_types and usable:
        lex = lexicon if lexicon else passage_lexicon(nlp, usable)
        if lex or glosses:
            for type_name in passage_types:
                factory = _PASSAGE_FACTORIES[type_name]
                seen_keys: set[Any] = set()
                for _ in range(count_per_type):
                    try:
                        ex = factory(
                            vocab_data=vocab_data, nlp=nlp,
                            lexicon=lex, glosses=glosses,
                            **extra_kwargs.get(type_name, {}),
                        )
                    except Exception:
                        continue
                    if ex is None:
                        continue
                    # Passage factories are independent draws; a passage with
                    # one dominant cluster would repeat the same drill.
                    key = _passage_dedupe_key(ex)
                    if key is not None:
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                    exercises.append(ex)

    return exercises


def generate_exercises(
    text: str,
    *,
    nlp: Any,
    vocab_data: VocabularyData | None = None,
    types: list[str] | None = None,
    count_per_type: int = 1,
    lexicon: dict[str, str] | None = None,
    glosses: dict[str, str] | None = None,
    kb: dict[str, dict[str, Any]] | None = None,
) -> list[Any]:
    """Given any plaintext Latin input, return exercises derived from it.

    The single front door for latincy-learn's ``plaintext -> exercises``
    abstraction. Segments ``text`` into sentences, then dispatches via
    :func:`generate_exercises_from_sentences`.

    Args:
        text: Raw Latin plaintext (one or more sentences).
        nlp: Loaded spaCy/LatinCy model used for segmentation + analysis.
        vocab_data: Optional enrichment for distractors/glosses. Not required;
            when absent, exercises are built from the text alone.
        types: Exercise type names to attempt. Defaults to all plaintext-derivable
            types (see ``ALL_TYPES``).
        count_per_type: Target number of exercises per type.
        lexicon: Optional explicit form->lemma map for vocab types (e.g. adapted
            from a latincy-vocab list built on this same text). When omitted, the
            lexicon is derived from the text's own content words.

    Returns:
        A list of prepared ``Exercise`` instances (possibly empty).
    """
    sentences = _segment(nlp, text)
    return generate_exercises_from_sentences(
        sentences,
        nlp=nlp,
        vocab_data=vocab_data,
        types=types,
        count_per_type=count_per_type,
        lexicon=lexicon,
        glosses=glosses,
        kb=kb,
    )


# -- Parallel corpus exercises ------------------------------------------------

_MIN_TILE_TOKENS = 4
_MAX_TILE_TOKENS = 12


def make_tile_assembly_exercise(
    nlp: Any,
    la_sentence: str,
    en_sentence: str,
    mode: str = "l2",
) -> TileAssemblyExercise | None:
    """Create a prepared TileAssemblyExercise, or None if unsuitable.

    Filters by token count (4-12 tiles) on the target side.
    """
    target = la_sentence if mode == "l2" else en_sentence
    token_count = len(target.split())
    if not (_MIN_TILE_TOKENS <= token_count <= _MAX_TILE_TOKENS):
        return None

    exercise = TileAssemblyExercise(nlp=nlp)
    exercise.prepare(la_sentence=la_sentence, en_sentence=en_sentence, mode=mode)
    return exercise


def make_translation_match_exercise(
    parallel_sentences: list[Sentence],
    target: Sentence | None = None,
    num_options: int = 4,
) -> TranslationMatchExercise | None:
    """Create a prepared TranslationMatchExercise, or None if insufficient data.

    Picks a target sentence and samples distractors from the parallel corpus.
    Prefers same-source distractors with similar length for harder exercises.
    """
    if len(parallel_sentences) < num_options:
        return None

    if target is None:
        target = random.choice(parallel_sentences)

    en_correct = target.metadata.get("en", "")
    if not en_correct:
        return None

    target_source = target.metadata.get("source_file", "")
    target_len = len(target.text.split())

    # All valid distractors (different translation text)
    candidates = [
        s for s in parallel_sentences
        if s is not target
        and s.metadata.get("en", "") != en_correct
    ]

    # Prefer same-source distractors (harder — same domain/style)
    same_source = [s for s in candidates if s.metadata.get("source_file", "") == target_source]

    # Among same-source, prefer similar length (within ±5 tokens)
    similar = [s for s in same_source if abs(len(s.text.split()) - target_len) <= 5]

    # Pick from best available pool
    if len(similar) >= num_options - 1:
        pool = similar
    elif len(same_source) >= num_options - 1:
        pool = same_source
    elif len(candidates) >= num_options - 1:
        pool = candidates
    else:
        return None

    distractor_sentences = random.sample(pool, num_options - 1)
    en_distractors = [s.metadata["en"] for s in distractor_sentences]

    exercise = TranslationMatchExercise()
    exercise.prepare(
        la_sentence=target.text,
        en_correct=en_correct,
        en_distractors=en_distractors,
    )
    return exercise


# -- Textbook-tradition types (registered last: textbook.py imports salience) --

from latincy_learn import textbook as _textbook  # noqa: E402
from latincy_learn import textbook_morph as _morph  # noqa: E402
from latincy_learn import textbook_rewrite as _rewrite  # noqa: E402
from latincy_learn.exercises.collocation_pair import CollocationPairExercise as _CollocationPairExercise  # noqa: E402

_SENTENCE_FACTORIES.update({
    "wh_question": _textbook.make_wh_question_exercise,
    "case_function": _textbook.make_case_function_exercise,
    "word_order": _textbook.make_word_order_exercise,
    "recall": _textbook.make_recall_exercise,
    "sentence_tiles": _textbook.make_sentence_tiles_exercise,
    "relative_pronoun": _textbook.make_relative_pronoun_exercise,
    "form_production": _morph.make_form_production_exercise,
    "transform": _morph.make_transform_exercise,
    "ending_cloze": _morph.make_ending_cloze_exercise,
    "principal_parts": _morph.make_principal_parts_exercise,
    "principal_parts_extended": _morph.make_principal_parts_extended_exercise,
    "relative_rewrite": _rewrite.make_relative_rewrite_exercise,
    "collocation_pair": make_collocation_pair_exercise,
    "participle_rewrite": _rewrite.make_participle_rewrite_exercise,
})
_PASSAGE_FACTORIES.update({
    "paradigm_sort": _morph.make_paradigm_sort_exercise,
    "decline_typed": _morph.make_decline_typed_exercise,
    "synopsis": _morph.make_synopsis_exercise,
})
_TYPE_CLASS.update({
    "wh_question": _textbook.WhQuestionExercise,
    "case_function": _textbook.CaseFunctionExercise,
    "word_order": _textbook.WordOrderExercise,
    "recall": _textbook.RecallExercise,
    "sentence_tiles": _textbook.SentenceTilesExercise,
    "relative_pronoun": _textbook.RelativePronounExercise,
    "form_production": _morph.FormProductionExercise,
    "transform": _morph.TransformExercise,
    "ending_cloze": _morph.EndingClozeExercise,
    "principal_parts": _morph.PrincipalPartsExercise,
    "principal_parts_extended": _morph.PrincipalPartsExtendedExercise,
    "paradigm_sort": _morph.ParadigmSortExercise,
    "decline_typed": _morph.DeclineTypedExercise,
    "synopsis": _morph.SynopsisExercise,
    "relative_rewrite": _rewrite.RelativeRewriteExercise,
    "collocation_pair": _CollocationPairExercise,
    "participle_rewrite": _rewrite.ParticipleRewriteExercise,
})

# Types whose factories want the passage's spelling conventions.
_ORTHOGRAPHY_TYPES = frozenset({
    "form_production", "transform", "ending_cloze", "principal_parts", "principal_parts_extended",
    "paradigm_sort", "decline_typed", "synopsis", "participle_rewrite",
    "mc_cloze", "double_cloze", "semantic_pair", "free_response",
})

# Blank types whose options come from the passage's own words (passage_pool).
_POOL_TYPES = frozenset({"mc_cloze", "double_cloze", "semantic_pair"})

# Passage-level grid types, fed the passage's content tokens.
_GRID_TYPES = frozenset({"paradigm_sort", "decline_typed", "synopsis"})

# Types fed the passage's content tokens (the grids, and collocation_pair's
# same-case distractors).
_PASSAGE_TOKEN_TYPES = _GRID_TYPES | {"collocation_pair"}
ALL_TYPES = tuple(_SENTENCE_FACTORIES) + tuple(_PASSAGE_FACTORIES)
