"""Preprocessing helpers for classical text similarity."""

from __future__ import annotations

import logging
import string
import warnings
from functools import lru_cache

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except ImportError:  # pragma: no cover
    raise ImportError("NLTK library not found. Please install it: pip install nltk") from None

_NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "wordnet": "corpora/wordnet.zip/wordnet/",
    "omw-1.4": "corpora/omw-1.4.zip/omw-1.4/",
    "stopwords": "corpora/stopwords",
}
_NLTK_DATA_DOWNLOADED = dict.fromkeys(_NLTK_RESOURCES, False)
REMOVE_PUNCTUATION_MAP = str.maketrans("", "", string.punctuation)


def _ensure_nltk_data(resource_name: str, download_dir: str | None = None) -> bool:
    """Ensure the requested NLTK resource exists locally."""

    if resource_name not in _NLTK_RESOURCES:
        warnings.warn(f"Attempting to ensure unknown NLTK resource: {resource_name}", RuntimeWarning, stacklevel=2)
        return False
    if _NLTK_DATA_DOWNLOADED.get(resource_name, False):
        return True

    try:
        nltk.data.find(_NLTK_RESOURCES[resource_name])
        _NLTK_DATA_DOWNLOADED[resource_name] = True
        return True
    except LookupError:
        logging.info("NLTK data '%s' not found locally. Attempting download...", resource_name)

    try:
        nltk.download(resource_name, download_dir=download_dir, quiet=True)
        nltk.data.find(_NLTK_RESOURCES[resource_name])
        _NLTK_DATA_DOWNLOADED[resource_name] = True
        logging.info("NLTK data '%s' downloaded and verified successfully.", resource_name)
        return True
    except Exception as error:
        warnings.warn(
            f"Failed to download or verify NLTK data '{resource_name}'. Dependent features might fail. Error: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return False


@lru_cache(maxsize=1)
def get_default_stopwords() -> set[str]:
    """Return the default English stopword set when available."""

    return set(stopwords.words("english")) if _ensure_nltk_data("stopwords") else set()


@lru_cache(maxsize=1)
def get_default_lemmatizer() -> WordNetLemmatizer:
    """Return the default lemmatizer and warn when support data is missing."""

    if _ensure_nltk_data("wordnet") and _ensure_nltk_data("omw-1.4"):
        return WordNetLemmatizer()
    warnings.warn(
        "WordNet or OMW-1.4 NLTK data not found or failed to download. Lemmatization might be impaired.",
        RuntimeWarning,
        stacklevel=2,
    )
    return WordNetLemmatizer()


@lru_cache(maxsize=1)
def get_default_stemmer() -> PorterStemmer:
    """Return the default Porter stemmer."""

    return PorterStemmer()


@lru_cache(maxsize=1024)
def preprocess_text_base(text: str) -> str:
    """Lowercase text and strip punctuation."""

    if not isinstance(text, str):
        return ""
    return text.lower().translate(REMOVE_PUNCTUATION_MAP)


@lru_cache(maxsize=1024)
def tokenize_text(text: str) -> tuple[str, ...]:
    """Tokenize text with NLTK and fall back to whitespace splitting."""

    if not isinstance(text, str):
        return ()

    _ensure_nltk_data("punkt")
    cleaned_text = ""
    try:
        cleaned_text = preprocess_text_base(text)
        return tuple(word_tokenize(cleaned_text))
    except Exception as error:
        logging.debug("word_tokenize failed for '%s...': %s", text[:50], error, exc_info=True)
        return tuple(cleaned_text.split())


@lru_cache(maxsize=1024)
def lemmatize_tokens(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Lemmatize the provided tokens."""

    lemmatizer = get_default_lemmatizer()
    try:
        return tuple(lemmatizer.lemmatize(token) for token in tokens)
    except Exception as error:
        logging.debug("Lemmatization failed for %s: %s", tokens[:5], error, exc_info=True)
        return tokens


@lru_cache(maxsize=1024)
def stem_tokens(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Stem the provided tokens."""

    stemmer = get_default_stemmer()
    return tuple(stemmer.stem(token) for token in tokens)


@lru_cache(maxsize=1024)
def filter_stopwords(tokens: tuple[str, ...], stop_words: frozenset[str] | None = None) -> tuple[str, ...]:
    """Remove stopwords and non-alphanumeric tokens."""

    resolved_stop_words = stop_words if stop_words is not None else frozenset(get_default_stopwords())
    return tuple(token for token in tokens if token not in resolved_stop_words and token.isalnum())


__all__ = [
    "REMOVE_PUNCTUATION_MAP",
    "_NLTK_DATA_DOWNLOADED",
    "_NLTK_RESOURCES",
    "_ensure_nltk_data",
    "filter_stopwords",
    "get_default_lemmatizer",
    "get_default_stemmer",
    "get_default_stopwords",
    "lemmatize_tokens",
    "preprocess_text_base",
    "stem_tokens",
    "tokenize_text",
]
