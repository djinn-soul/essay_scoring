"""NLP support exports."""

from essay_scoring.nlp.nltk_setup import REQUIRED_RESOURCES, ensure_nltk_resources
from essay_scoring.nlp.preprocess import (
    PUNCTUATION_TABLE,
    check_for_repeating_sequences,
    contains_sufficient_grammatical_structure,
    eval_based_on_length,
    eval_based_on_repetition,
    get_first_unique_word_sequence,
    get_unique_words_from_string,
    is_answer_exact_match_to_question,
    remove_punctuation,
    remove_question_from_answer_ends,
    remove_unbalanced_repetition,
)

__all__ = [
    "PUNCTUATION_TABLE",
    "REQUIRED_RESOURCES",
    "check_for_repeating_sequences",
    "contains_sufficient_grammatical_structure",
    "ensure_nltk_resources",
    "eval_based_on_length",
    "eval_based_on_repetition",
    "get_first_unique_word_sequence",
    "get_unique_words_from_string",
    "is_answer_exact_match_to_question",
    "remove_punctuation",
    "remove_question_from_answer_ends",
    "remove_unbalanced_repetition",
]
