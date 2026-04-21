"""Compatibility wrapper for packaged classical similarity utilities."""

from essay_scoring.classic_similarity import (
    BM25,
    BleuResult,
    BleuScorer,
    REMOVE_PUNCTUATION_MAP,
    SimilarityCalculator,
    TFIDFCalculator,
    _NLTK_DATA_DOWNLOADED,
    _NLTK_RESOURCES,
    _ensure_nltk_data,
    _worker_calculate_single_pair,
    calculate_bm25,
    filter_stopwords,
    get_default_lemmatizer,
    get_default_stemmer,
    get_default_stopwords,
    lemmatize_tokens,
    preprocess_text_base,
    run_classic_similarity_example,
    stem_tokens,
    tokenize_text,
)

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

if __name__ == "__main__":  # pragma: no cover
    run_classic_similarity_example()
