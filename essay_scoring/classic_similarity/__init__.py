"""Classical text similarity exports."""

from essay_scoring.classic_similarity.bleu import BM25, BleuScorer, calculate_bm25
from essay_scoring.classic_similarity.calculator import SimilarityCalculator, _worker_calculate_single_pair
from essay_scoring.classic_similarity.example import run_classic_similarity_example
from essay_scoring.classic_similarity.models import BleuResult
from essay_scoring.classic_similarity.preprocessing import (
    REMOVE_PUNCTUATION_MAP,
    _NLTK_DATA_DOWNLOADED,
    _NLTK_RESOURCES,
    _ensure_nltk_data,
    filter_stopwords,
    get_default_lemmatizer,
    get_default_stemmer,
    get_default_stopwords,
    lemmatize_tokens,
    preprocess_text_base,
    stem_tokens,
    tokenize_text,
)
from essay_scoring.classic_similarity.tfidf import TFIDFCalculator

__all__ = [
    "BM25",
    "BleuResult",
    "BleuScorer",
    "REMOVE_PUNCTUATION_MAP",
    "SimilarityCalculator",
    "TFIDFCalculator",
    "_NLTK_DATA_DOWNLOADED",
    "_NLTK_RESOURCES",
    "_ensure_nltk_data",
    "_worker_calculate_single_pair",
    "calculate_bm25",
    "filter_stopwords",
    "get_default_lemmatizer",
    "get_default_stemmer",
    "get_default_stopwords",
    "lemmatize_tokens",
    "preprocess_text_base",
    "run_classic_similarity_example",
    "stem_tokens",
    "tokenize_text",
]
