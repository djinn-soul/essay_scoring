"""TF-IDF utilities for classical text similarity."""

from __future__ import annotations

import logging
import math
from typing import Any

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances

from essay_scoring.classic_similarity.preprocessing import filter_stopwords, lemmatize_tokens, tokenize_text
from essay_scoring.models import TfidfConfig


class TFIDFCalculator:
    """Compute TF-IDF features and derived pairwise metrics."""

    def __init__(
        self,
        *,
        use_lemmatization: bool,
        use_stopwords: bool,
        stop_words: set[str],
        tfidf_config: TfidfConfig,
        **tfidf_kwargs: Any,
    ) -> None:
        self.use_lemmatization = use_lemmatization
        self.use_stopwords = use_stopwords
        self.frozen_stop_words = frozenset(stop_words)
        self._tokenizer = self._build_tokenizer()
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._tokenizer,
            token_pattern=tfidf_config.token_pattern if not self._tokenizer else None,
            stop_words=list(self.frozen_stop_words) if self.use_stopwords and not self._tokenizer else None,
            ngram_range=tfidf_config.ngram_range,
            max_df=tfidf_config.max_df,
            min_df=tfidf_config.min_df,
            **tfidf_kwargs,
        )

    def _build_tokenizer(self) -> Any:
        """Build a custom tokenizer when text preprocessing is enabled."""

        if not self.use_lemmatization and not self.use_stopwords:
            return None

        current_stop_words = self.frozen_stop_words

        def tokenizer_func(text: str) -> list[str]:
            tokens = tokenize_text(text)
            if self.use_lemmatization:
                tokens = lemmatize_tokens(tokens)
            if self.use_stopwords:
                tokens = filter_stopwords(tokens, current_stop_words)
            return list(tokens)

        return tokenizer_func

    def fit_transform(self, texts: list[str] | tuple[str, ...]) -> csr_matrix:
        """Fit TF-IDF on the provided texts and return a CSR matrix."""

        try:
            return csr_matrix(self.vectorizer.fit_transform(texts))
        except Exception:
            logging.debug("TF-IDF fit_transform failed for input texts.", exc_info=True)
            return csr_matrix((len(texts), 0), dtype=float)

    def calculate_metrics_pairwise(self, text1: str, text2: str) -> dict[str, float | None]:
        """Calculate TF-IDF based metrics for a text pair."""

        metrics: dict[str, float | None] = {}
        try:
            tfidf_matrix = self.fit_transform([text1, text2])
            if tfidf_matrix.shape[1] == 0:
                both_empty = not text1.strip() and not text2.strip()
                return {
                    "tfidf_cosine_similarity": 1.0 if both_empty else 0.0,
                    "tfidf_jaccard_distance": 0.0 if both_empty else 1.0,
                    "tfidf_euclidean_distance": 0.0 if both_empty else float("inf"),
                    "tfidf_manhattan_distance": 0.0 if both_empty else float("inf"),
                    "tfidf_minkowski_distance": 0.0 if both_empty else float("inf"),
                    "tfidf_hamming_distance": 0.0 if both_empty else 1.0,
                }

            cosine_value = cosine_similarity(tfidf_matrix)[0, 1]
            metrics["tfidf_cosine_similarity"] = (
                float(cosine_value) if not math.isnan(cosine_value) else (1.0 if not text1.strip() and not text2.strip() else 0.0)
            )
            dense_matrix = tfidf_matrix.toarray()
            metrics["tfidf_euclidean_distance"] = float(pairwise_distances(dense_matrix, metric="euclidean")[0, 1])
            metrics["tfidf_manhattan_distance"] = float(pairwise_distances(dense_matrix, metric="manhattan")[0, 1])
            metrics["tfidf_minkowski_distance"] = float(pairwise_distances(dense_matrix, metric="minkowski")[0, 1])

            binary_matrix = (dense_matrix > 0).astype(bool)
            if binary_matrix[0].any() or binary_matrix[1].any():
                jaccard_value = pairwise_distances(binary_matrix, metric="jaccard")[0, 1]
                metrics["tfidf_jaccard_distance"] = float(jaccard_value) if not math.isnan(jaccard_value) else 1.0
                metrics["tfidf_hamming_distance"] = float(pairwise_distances(binary_matrix.astype(int), metric="hamming")[0, 1])
            else:
                metrics["tfidf_jaccard_distance"] = 0.0
                metrics["tfidf_hamming_distance"] = 0.0
        except Exception as error:
            logging.debug("Error calculating TF-IDF metrics: %s", error, exc_info=True)
            for metric_name in [
                "tfidf_cosine_similarity",
                "tfidf_euclidean_distance",
                "tfidf_manhattan_distance",
                "tfidf_jaccard_distance",
                "tfidf_hamming_distance",
                "tfidf_minkowski_distance",
            ]:
                metrics.setdefault(metric_name, None)
        return metrics


__all__ = ["TFIDFCalculator"]
