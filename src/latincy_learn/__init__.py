"""latincy_learn — Latin exercise builder powered by LatinCy models/tools/datasets."""
from latincy_learn.base import (
    ErrorType,
    Exercise,
    ExerciseResult,
    InteractionRecord,
    Lesson,
)
from latincy_learn.data.corpus import (
    SAMPLE_SENTENCES,
    Sentence,
    load_conllu,
    load_sample_sentences,
    load_sentences,
    load_text_file,
)
from latincy_learn.exercises.cloze import ClozeExercise
from latincy_learn.exercises.column_match import STARTER_LEXICON, ColumnMatchExercise
from latincy_learn.exercises.double_cloze import DoubleClozeExercise
from latincy_learn.exercises.free_response_cloze import FreeResponseClozeExercise
from latincy_learn.exercises.match_madness import MatchMadnessExercise
from latincy_learn.exercises.free_translation import FreeTranslationExercise
from latincy_learn.exercises.semantic_pair_cloze import SemanticPairClozeExercise
from latincy_learn.exercises.tile_assembly import TileAssemblyExercise
from latincy_learn.exercises.translation_match import TranslationMatchExercise
from latincy_learn.data.parallel import load_parallel_sentences
from latincy_learn.data.primers import PRIMER_LEVELS, discover_primers, load_primer_sentences
from latincy_learn.data.treebank import discover_treebanks, load_treebank_sentences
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
    select_cloze_target,
    select_collocation_pair,
)
from latincy_learn.logging.logger import InteractionLogger
from latincy_learn.docs import ExerciseSet, exercises_from_doc
from latincy_learn.pipeline import ExerciseConfig, ExercisePipeline

__version__ = "0.1.0"

__all__ = [
    "ExerciseSet",
    "exercises_from_doc",
    "ExerciseConfig",
    "ExercisePipeline",
    "ErrorType",
    "Exercise",
    "ExerciseResult",
    "InteractionRecord",
    "Lesson",
    "ClozeExercise",
    "DoubleClozeExercise",
    "ColumnMatchExercise",
    "FreeResponseClozeExercise",
    "MatchMadnessExercise",
    "FreeTranslationExercise",
    "SemanticPairClozeExercise",
    "TileAssemblyExercise",
    "TranslationMatchExercise",
    "InteractionLogger",
    "VocabularyData",
    "Sentence",
    "SAMPLE_SENTENCES",
    "STARTER_LEXICON",
    "PRIMER_LEVELS",
    "discover_primers",
    "load_primer_sentences",
    "discover_treebanks",
    "load_treebank_sentences",
    "load_parallel_sentences",
    "load_sentences",
    "load_sample_sentences",
    "load_text_file",
    "load_conllu",
    "select_cloze_target",
    "make_cloze_exercise",
    "make_free_response_exercise",
    "make_match_madness_exercise",
    "make_semantic_pair_exercise",
    "make_tile_assembly_exercise",
    "make_translation_exercise",
    "make_translation_match_exercise",
    "make_vocab_exercise",
    "select_collocation_pair",
]
