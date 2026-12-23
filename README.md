<img src="https://raw.githubusercontent.com/latincy/latincy-learn/main/assets/latincy-learn-logo.jpg" alt="LatinCy Learn" width="400">

[![PyPI version](https://img.shields.io/pypi/v/latincy-learn.svg)](https://pypi.org/project/latincy-learn/)
[![Python versions](https://img.shields.io/pypi/pyversions/latincy-learn.svg)](https://pypi.org/project/latincy-learn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/latincy/latincy-learn/blob/main/LICENSE)

**Latin exercise builder powered by [LatinCy](https://github.com/latincy) models/tools/datasets.**

`latincy-learn` takes *any* Latin text, runs it through a LatinCy spaCy model, and
returns exercises with answer keys: 28 types in 7 families (morphology, syntax,
vocabulary, semantics, entities, reading, production). Answers are read from
the model's annotations (lemmas, morphology, dependency parse, named entities);
with the `[lexicon]` extra, glosses, inflected forms and principal parts are
sourced from [`latincy-lexicon`](https://github.com/latincy/latincy-lexicon). 
Exercises can be exported as a JSON bank or a Markdown
worksheet, or built into a static drill site with spaced-repetition scheduling.

## Install

The base install is **stdlib-only** — no spaCy, no model — and covers
everything needed to *generate* exercises from pre-annotated input (the
substrate adapter below) and to serve the drill engine assets:

```bash
pip install latincy-learn
```

Running the NLP pipeline itself (analyzing raw Latin text with LatinCy)
is an optional extra:

```bash
pip install 'latincy-learn[model]'     # spaCy
pip install "https://huggingface.co/latincy/la_core_web_lg/resolve/main/la_core_web_lg-3.9.8-py3-none-any.whl"
```

<!-- extras:begin (generated from `latincy-learn-catalog --extras`; tests/test_catalog.py checks it) -->
| extra | installs | needed for |
|---|---|---|
| `[model]` | spacy | `ExercisePipeline`, `latincy-learn`, `latincy-learn-generate-bank`, `latincy-build-site` |
| `[lexicon]` | latincy-lexicon | `transform`, `principal_parts`, `principal_parts_extended`, `decline_typed`, `synopsis`, `participle_rewrite`; the `gloss` layer |
| `[readers]` | latincy-readers | `latincy-learn`, `latincy-learn-generate-bank`: sentences from a corpus (`--reader`; not needed with `--input FILE`) |
<!-- extras:end -->

```bash
pip install 'latincy-learn[lexicon]'   # latincy-lexicon
pip install 'latincy-learn[readers]'   # latincy-readers
```

Modules that need the model print an install hint when the extra is missing.

## Two ways in

**1. From raw text (needs `[model]`)** — the classic path: run LatinCy over a
passage and generate an exercise bank:

```bash
latincy-learn-generate-bank --source text --input passage.txt --output bank.json
latincy-build-site texts/ site/   # static drill site from a folder of txt/txtd files
latincy-learn generate -t passage.txt -e principal_parts -n 25 -o quiz.md   # one type, 25 different items, worksheet with answer key
```

**2. From pre-annotated input (no model)** — `bank_from_substrate` builds a
bank from a substrate file (`*.machine.json`: `{meta, tokens, annotations}`,
with lemma, morphology, gloss and entity layers already on the tokens).
Nothing is re-analyzed, so the base install is enough:

```python
from latincy_learn.data.substrate import bank_from_substrate

bank = bank_from_substrate(machine_dict, count_per_type=5, seed="my-work-1")
```

NB: This feature is primarily designed to support forthcoming LatinCy pedagogical tools.

## One exercise type from a passage

`latincy-learn generate` makes a quiz of one exercise type from one passage: up to `-n` items, each on a different word. It needs `[model]`; `principal_parts` and the other types that list `lexicon` also need `[lexicon]`. The passage here is the first paragraph of the Perseus story in Ritchie's *Fabulae Faciles*, at `examples/ritchie-perseus-1.txt` in this repository (not in the installed package).

```bash
latincy-learn generate -e list    # every type, its aliases and the layers it needs
latincy-learn generate -t examples/ritchie-perseus-1.txt -e principal_parts -n 10 --seed perseus
```

```text
10 principal_parts items from ritchie-perseus-1.txt (10 different words)
principal_parts: ritchie-perseus-1.txt
Fill the blanked slot of a dictionary entry.

 1. narro, narrare, _____, narratum
    = narravi

 2. appello, appellare, _____, appellatum
    = appellavi
 ...
 5. includo, _____, inclusi, inclusum
    = includere
 ...
10. comprehendo, comprehendere, _____, comprehensum
    = comprehendi
```

`principal_parts` takes the passage's verbs, and the answer is typed; `--choices` shows four options instead (the right part and wrong formations such as *narrivi*, *narrui*). `principal_parts_extended` (`-e ppx`) adds nouns: the genitive or the gender (*poeta, _____, m.*).

`-o quiz.md` writes the same items as a worksheet with an answer key, and `-o quiz.json` as a bank for the drill engine. `--seed` gives the same quiz again. `-e` takes a type name, an alias or a unique prefix (`pp`, `prinparts`). If the passage gives fewer items than `-n`, the message says how many it found.

A walk-through of the exercise types on the same passage, from the analysis to the items: [notebooks/exercises.ipynb](https://github.com/latincy/latincy-learn/blob/main/notebooks/exercises.ipynb).

## Exercise types

<!-- catalog:begin (generated from `latincy-learn-catalog --readme`; tests/test_catalog.py checks it) -->
**Morphology (12)**

| type | what the learner does | required layers | modeled on |
|---|---|---|---|
| `mc_cloze` | one word blanked; choose from options | lemma, morph | D'Ooge passim |
| `free_response` | type the missing word | lemma, morph | Initium §III |
| `double_cloze` | two blanks on a grammatical contrast (case, tense); choose each | lemma, morph | Ora Maritima Preparations p. 60 |
| `morph_parse` | give a word's case, number, etc. | morph | D'Ooge §34 |
| `form_production` | lemma given; type the form the sentence needs | lemma, morph | Initium §XIV |
| `transform` | choose the form or sentence after one feature changes | lemma, lexicon, morph | Initium §§VIII–XVII; Ora Maritima p. 124; D'Ooge §§26, 30 |
| `ending_cloze` | choose the ending that makes the adjective agree | lemma, morph, syntax | Initium §§I, II, IV, VI, VIII |
| `principal_parts` | fill the blanked slot of a dictionary entry | lemma, lexicon | D'Ooge §§367, 515 |
| `principal_parts_extended` | fill the blanked slot of a dictionary entry | lemma, lexicon | D'Ooge §§367, 515 |
| `paradigm_sort` | place each form in its cell of the grid | lemma, morph | D'Ooge §§505, 520 |
| `decline_typed` | type the declension; attested cells are given | lemma, lexicon, morph | D'Ooge §§59–94 |
| `synopsis` | one person and number through every tense, active and passive | lemma, lexicon, morph | D'Ooge §198 |

**Syntax (7)**

| type | what the learner does | required layers | modeled on |
|---|---|---|---|
| `dep_click` | click the word related to a prompt word (subject, object, possessor…) | syntax | D'Ooge §47 |
| `wh_question` | a generated Latin question; click the answer in the sentence | morph, syntax | Initium §I EXERCITATIO; Ora Maritima pp. 102 ff.; D'Ooge §40 |
| `case_function` | choose the function of the highlighted word | morph, syntax | D'Ooge §§34, 43a, 47, 50a |
| `word_order` | click the word in an emphatic position | syntax | D'Ooge §§69, 118 |
| `relative_pronoun` | pick the pronoun that agrees with its antecedent and role | morph, syntax | Initium §III |
| `relative_rewrite` | rewrite "… et is …" as one sentence with a relative clause | morph, syntax | Initium §III |
| `participle_rewrite` | choose the participle that replaces a relative clause | lemma, lexicon, morph, syntax | D'Ooge §378 |

**Vocabulary (3)**

| type | what the learner does | required layers | modeled on |
|---|---|---|---|
| `column_match` | match Latin words to meanings (form to lemma when there are no glosses) | lemma | D'Ooge §§26, 502–503 |
| `match_madness` | the same, timed; scored on speed and accuracy | lemma | D'Ooge §§502–503 |
| `free_translation` | one word shown as its English gloss; type the Latin form | gloss | D'Ooge passim |

**Semantics, entities, reading, production (6)**

| type | family | what the learner does | required layers | modeled on |
|---|---|---|---|---|
| `odd_one_out` | semantics | four options; one does not belong | vectors | — |
| `semantic_pair` | semantics | two blanks whose words often co-occur | ppmi | — |
| `who_is_who` | entities | a name is gapped; choose among the passage's names | entity | — |
| `recall` | production | reproduce a sentence after a timed look | — | A New Latin Primer, Authors' Foreword |
| `sentence_tiles` | reading | rebuild a just-read sentence in the author's order | — | Initium §II; A New Latin Primer, Authors' Foreword |
| `collocation_pair` | semantics | fill both words of a marked collocation | collocation | — |

**Display options (1)**

| option | what it does | modeled on |
|---|---|---|
| `memory_mode` | answer `wh_question` and `dep_click` from memory | Initium §II |

**Layers**

| layer | meaning |
|---|---|
| `lemma`, `morph`, `syntax`, `entity` | the model's lemmas, morphology, dependency parse and named entities |
| `gloss` | English glosses from latincy-lexicon |
| `lexicon` | latincy-lexicon is installed (inflection and principal parts) |
| `vectors` | the model has word vectors |
| `ppmi` | collocation statistics were supplied |
| `collocation` | the input marks collocations |
<!-- catalog:end -->

## The drill engine

`latincy_learn/templates/drill_engine.js` + `drill.css` ship as package
data: a dependency-free IIFE exposing
`window.LatincyDrills.mount(slotEl, bank, {progressEl, filterEl, skipEl})`,
styled entirely through `--ld-*` custom properties so a host page can retheme
it by overriding those. This repo's own site builder 
inlines the same two files — single-sourced, never vendored.

## Select bibliography

<!-- bibliography:begin (generated from `latincy-learn-catalog --bibliography`; tests/test_catalog.py checks it) -->
- Leitner, S. 1972. So lernt man lernen: der Weg zum Erfolg. Freiburg.
- Woźniak, P., and Gorzelańczyk, E. 1994. “Optimization of Repetition Spacing in the Practice of Learning.” Acta Neurobiologiae Experimentalis 54 (1) (March 31): 59–62. https://pubmed.ncbi.nlm.nih.gov/8023714/.
<!-- bibliography:end -->

### Textbooks

<!-- works:begin (generated from `latincy-learn-catalog --works`; tests/test_catalog.py checks it) -->
- Appleton, R. B., and W. H. S. Jones. *Initium: A First Latin Course on the Direct Method*. Cambridge: Cambridge University Press, 1916. [Latin Wikisource](https://la.wikisource.org/wiki/Liber:Initium;_a_first_Latin_course_on_the_direct_method_%28IA_initiumfirstlati00appl%29.pdf).
- D'Ooge, Benjamin L. *Latin for Beginners*. Boston: Ginn and Company, 1911. [English Wikisource](https://en.wikisource.org/wiki/Latin_for_beginners_%281911%29).
- Maxey, Mima, and Marjorie J. Fay. *A New Latin Primer*. Boston: D. C. Heath and Company, 1933. [Latin Wikisource](https://la.wikisource.org/wiki/A_New_Latin_Primer).
- Sonnenschein, E. A. *Ora Maritima: A Latin Story for Beginners, with Grammar and Exercises*. 6th ed. London: Swan Sonnenschein & Co., 1909. [English Wikisource](https://en.wikisource.org/wiki/Ora_Maritima).
<!-- works:end -->

## Development

From a clone of the repository:

```bash
uv sync          # pytest, spaCy, la_core_web_lg, latincy-lexicon
uv run pytest
```

## Credits

### Text Collections

The CLIs can read collections through [latincy-readers](https://github.com/latincy/latincy-readers); no collections ship with this package.

### Public Domain Latin Textbooks

The following public domain Latin textbooks from Wikisource, Wikimedia Commons, and Project Gutenberg have been used for text examples as well as to model exercise types:

<!-- credits:start (generated from the LatinCy resource catalog; do not edit by hand) -->
| Source | Rights holder | License | Use |
|---|---|---|---|
| [Ritchie, Fabulae Faciles, ed. Kirtland (New York: Longmans, Green, 1903), Project Gutenberg #8997](https://www.gutenberg.org/ebooks/8997) | — | Public domain | included |
| [Appleton and Jones, Initium (Cambridge UP, 1916)](https://commons.wikimedia.org/wiki/File:Initium;_a_first_Latin_course_on_the_direct_method_(IA_initiumfirstlati00appl).pdf) | — | Public domain | cited |
| [D'Ooge, Latin for Beginners (Boston: Ginn, 1911)](https://en.wikisource.org/wiki/Latin_for_beginners_%281911%29) | — | Public domain | cited |
| [Maxey and Fay, A New Latin Primer (Boston: D. C. Heath, 1933)](https://commons.wikimedia.org/wiki/File:MAXEY,_Mima;_FAY,_Marjorie_-_A_New_Latin_Primer_(1933).pdf) | — | Public domain | cited |
| [Sonnenschein, Ora Maritima (London: Swan Sonnenschein, 6th ed., 1909)](https://en.wikisource.org/wiki/Ora_Maritima) | — | Public domain | cited |
<!-- credits:end -->

## Citation

See [CITATION.cff](https://github.com/latincy/latincy-learn/blob/main/CITATION.cff).

## License

Code: MIT ([LICENSE](https://github.com/latincy/latincy-learn/blob/main/LICENSE)).
