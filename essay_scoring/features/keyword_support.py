"""Support utilities for keyword matching."""

from __future__ import annotations

import logging
import string
from functools import lru_cache
from typing import Optional

try:
    from nltk import pos_tag
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except ImportError as error:  # pragma: no cover - environment bootstrap failure
    missing_lib = "nltk"
    message = f"Missing {missing_lib}. Please install it (e.g., `pip install {missing_lib}`). Original error: {error}"
    raise ImportError(message) from error

logger = logging.getLogger(__name__)
PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
DEFAULT_ALLOWED_POS_TAGS = {"NN", "NNS", "NNP", "NNPS", "JJ", "JJR", "JJS"}

_LEMMA_INIT_FAILED = False
_GLOBAL_LEMMATIZER: Optional[WordNetLemmatizer] = None
try:
    _GLOBAL_LEMMATIZER = WordNetLemmatizer()
    _ = _GLOBAL_LEMMATIZER.lemmatize("tests")
except LookupError as error:  # pragma: no cover - depends on import-time nltk state
    logger.error(
        "NLTK LookupError initializing WordNetLemmatizer: %s. Ensure 'wordnet' and 'omw-1.4' NLTK data are downloaded.",
        error,
    )
    _LEMMA_INIT_FAILED = True
except Exception as error:  # pragma: no cover - defensive import-time guard
    logger.error("Unexpected error initializing WordNetLemmatizer: %s", error)
    _LEMMA_INIT_FAILED = True


def resolve_allowed_pos_tags(use_pos_tagging: bool, allowed_pos_tags: Optional[set[str]]) -> Optional[set[str]]:
    """Resolve the effective POS-tag allowlist for keyword extraction."""

    if not use_pos_tagging or allowed_pos_tags:
        return allowed_pos_tags
    logger.info(
        "POS tagging is enabled, but no specific POS tags were provided. Using default allowed_pos_tags.",
    )
    return DEFAULT_ALLOWED_POS_TAGS


def resolve_lemmatization(requested: bool) -> bool:
    """Resolve whether lemmatization can be used safely."""

    if not requested or not _LEMMA_INIT_FAILED:
        return requested
    logger.error(
        "Lemmatization was requested, but the global WordNetLemmatizer failed to initialize. "
        "Lemmatization will be disabled for keyword scoring.",
    )
    return False


def load_stop_words(custom_stop_words: Optional[set[str]]) -> tuple[set[str], bool]:
    """Load NLTK stopwords and merge them with any custom stop words."""

    try:
        nltk_stopwords = set(stopwords.words("english"))
        stopwords_loaded = True
    except LookupError:
        logger.exception(
            "Failed to load NLTK English stopwords (NLTK data 'stopwords' likely missing). Proceeding without them.",
        )
        nltk_stopwords = set()
        stopwords_loaded = False
    except Exception:
        logger.exception("An unexpected error occurred while loading NLTK stopwords.")
        nltk_stopwords = set()
        stopwords_loaded = False

    stop_words = nltk_stopwords.union(custom_stop_words or set())
    if not stop_words and stopwords_loaded:
        logger.info("NLTK stopwords loaded, but the final stopword set is empty.")
    if not stop_words and not stopwords_loaded:
        logger.warning("No stopwords are defined. Stopword filtering will have no effect.")
    return stop_words, stopwords_loaded


@lru_cache(maxsize=128)
def preprocess_text(text: str, stop_words_set: frozenset[str]) -> list[str]:
    """Lowercase, tokenize, and remove punctuation and stopwords from text."""

    if not isinstance(text, str) or not text.strip():
        logger.debug("Preprocessing received empty or invalid text.")
        return []
    try:
        cleaned_text = text.lower().translate(PUNCTUATION_TABLE)
        tokens = word_tokenize(cleaned_text)
        return [token for token in tokens if token.isalnum() and token not in stop_words_set]
    except LookupError:
        logger.exception("NLTK LookupError during preprocessing for text: '%s...'", text[:50])
        return []
    except Exception:
        logger.exception("Unexpected error during basic preprocessing of text: '%s...'.", text[:50])
        return []


@lru_cache(maxsize=128)
def normalize_tokens(
    tokens: tuple[str, ...],
    *,
    use_lemmatization: bool,
    lemmatizer: Optional[WordNetLemmatizer],
) -> tuple[str, ...]:
    """Normalize tokens with lemmatization when it is enabled and available."""

    if not use_lemmatization or lemmatizer is None:
        return tokens
    try:
        return tuple(lemmatizer.lemmatize(token) for token in tokens)
    except LookupError:
        logger.exception("NLTK LookupError during lemmatization of %s tokens.", len(tokens))
        return tokens
    except Exception:
        logger.exception("Unexpected error during lemmatization of %s tokens.", len(tokens))
        return tokens


@lru_cache(maxsize=128)
def get_pos_tags(tokens: tuple[str, ...]) -> list[tuple[str, str]]:
    """Return POS tags for tokens or an empty list when tagging fails."""

    if not tokens:
        return []
    try:
        return pos_tag(list(tokens))
    except LookupError:
        logger.exception("NLTK LookupError during POS tagging of %s tokens.", len(tokens))
        return []
    except Exception:
        logger.exception("Unexpected error during POS tagging of %s tokens.", len(tokens))
        return []


__all__ = [
    "DEFAULT_ALLOWED_POS_TAGS",
    "PUNCTUATION_TABLE",
    "_GLOBAL_LEMMATIZER",
    "_LEMMA_INIT_FAILED",
    "get_pos_tags",
    "load_stop_words",
    "normalize_tokens",
    "preprocess_text",
    "resolve_allowed_pos_tags",
    "resolve_lemmatization",
]
