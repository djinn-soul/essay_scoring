"""Keyword matching implementation."""

from __future__ import annotations

import logging
from typing import Any, Optional

from essay_scoring.models import KeywordMatcherConfig, KeywordMatcherScore, MatcherScores

from essay_scoring.features.keyword_support import (
    DEFAULT_ALLOWED_POS_TAGS,
    PUNCTUATION_TABLE,
    _GLOBAL_LEMMATIZER,
    get_pos_tags,
    load_stop_words,
    normalize_tokens,
    preprocess_text,
    resolve_allowed_pos_tags,
    resolve_lemmatization,
)

logger = logging.getLogger(__name__)


class KeywordMatcher:
    """Match keywords from one paragraph against another paragraph."""

    _preprocess_text = staticmethod(preprocess_text)
    _normalize_tokens = staticmethod(normalize_tokens)
    _get_pos_tags = staticmethod(get_pos_tags)

    def __init__(self, config: Optional[KeywordMatcherConfig] = None) -> None:
        self.config = config or KeywordMatcherConfig()
        self.resolved_allowed_pos_tags = resolve_allowed_pos_tags(
            self.config.use_pos_tagging,
            self.config.allowed_pos_tags,
        )
        self.effective_use_lemmatization = resolve_lemmatization(self.config.use_lemmatization)
        self.stop_words, self._stopwords_loaded = load_stop_words(self.config.custom_stop_words)
        logger.info(
            "KeywordMatcher initialized with settings: lemmatization=%s pos_tagging=%s stopwords_loaded=%s",
            self.effective_use_lemmatization,
            self.config.use_pos_tagging,
            self._stopwords_loaded,
        )

    def _normalize_keyword_tokens(self, tokens: tuple[str, ...]) -> set[str]:
        normalized_tokens = self._normalize_tokens(
            tokens,
            use_lemmatization=self.effective_use_lemmatization,
            lemmatizer=_GLOBAL_LEMMATIZER,
        )
        return set(normalized_tokens)

    def _extract_keywords_from_a(self, paragraph_a: str) -> set[str]:
        processed_tokens = self._preprocess_text(paragraph_a, frozenset(self.stop_words))
        if not processed_tokens:
            logger.warning("Keyword extraction from Paragraph A failed: preprocessing returned no tokens.")
            return set()

        processed_tokens_tuple = tuple(processed_tokens)
        if not self.config.use_pos_tagging:
            return self._normalize_keyword_tokens(processed_tokens_tuple)

        if not self.resolved_allowed_pos_tags:
            logger.error("POS tagging is enabled, but no allowed POS tags are set.")
            return set()

        tagged_tokens = self._get_pos_tags(processed_tokens_tuple)
        if not tagged_tokens:
            logger.error("Keyword extraction from Paragraph A failed: POS tagging returned no results.")
            return set()

        pos_filtered_tokens = tuple(word for word, tag in tagged_tokens if tag in self.resolved_allowed_pos_tags)
        if not pos_filtered_tokens:
            logger.warning("No tokens from Paragraph A matched the allowed POS tags.")
            return set()

        return self._normalize_keyword_tokens(pos_filtered_tokens)

    def _calculate_vocab_cosine(self, paragraph_a: str, paragraph_b: str) -> float:
        stop_words = frozenset(self.stop_words)
        tokens_a = self._preprocess_text(paragraph_a, stop_words)
        tokens_b = self._preprocess_text(paragraph_b, stop_words)
        if not tokens_a and not tokens_b:
            logger.warning("Both paragraphs are empty after preprocessing. Vocabulary cosine similarity is 0.")
            return 0.0

        set_a = set(tokens_a)
        set_b = set(tokens_b)
        combined_vocabulary = set_a.union(set_b)

        vector_a = [1 if word in set_a else 0 for word in combined_vocabulary]
        vector_b = [1 if word in set_b else 0 for word in combined_vocabulary]
        dot_product = sum(a_val * b_val for a_val, b_val in zip(vector_a, vector_b, strict=False))
        norm_a = sum(value**2 for value in vector_a) ** 0.5
        norm_b = sum(value**2 for value in vector_b) ** 0.5
        denominator = norm_a * norm_b
        return dot_product / denominator if denominator else 0.0

    def _calculate_keyword_coverage_components(self, keywords_a_set: set[str], paragraph_b: str) -> dict[str, Any]:
        processed_tokens_b = self._preprocess_text(paragraph_b, frozenset(self.stop_words))
        if not processed_tokens_b:
            logger.warning("Paragraph B is empty after preprocessing. Keyword coverage score is 0.")
            return {"matched_keywords": [], "matched_keyword_count": 0, "keyword_coverage_score": 0.0}

        normalized_tokens_b = self._normalize_keyword_tokens(tuple(processed_tokens_b))
        matched_keywords = sorted(keywords_a_set.intersection(normalized_tokens_b))
        matched_keyword_count = len(matched_keywords)
        keyword_coverage_score = matched_keyword_count / len(keywords_a_set) if keywords_a_set else 0.0
        return {
            "matched_keywords": matched_keywords,
            "matched_keyword_count": matched_keyword_count,
            "keyword_coverage_score": keyword_coverage_score,
        }

    def find_matches_and_score(self, paragraph_a: str, paragraph_b: str) -> MatcherScores:
        vocab_cosine_score = self._calculate_vocab_cosine(paragraph_a, paragraph_b)
        keywords_a = self._extract_keywords_from_a(paragraph_a)
        coverage = {"matched_keywords": [], "matched_keyword_count": 0, "keyword_coverage_score": 0.0}
        if keywords_a:
            coverage = self._calculate_keyword_coverage_components(keywords_a, paragraph_b)

        keyword_scores = KeywordMatcherScore(
            keywords_from_a_count=len(keywords_a),
            matched_keyword_count=coverage["matched_keyword_count"],
            keyword_coverage_score=min(coverage["keyword_coverage_score"], 1.0),
            vocabulary_cosine_similarity=min(vocab_cosine_score, 1.0),
            reference_keywords=sorted(keywords_a),
            matched_keywords=coverage["matched_keywords"],
        )
        return MatcherScores(
            matched_keywords=coverage["matched_keywords"],
            keywords_matcher_result=keyword_scores,
        )


__all__ = [
    "DEFAULT_ALLOWED_POS_TAGS",
    "PUNCTUATION_TABLE",
    "KeywordMatcher",
]
