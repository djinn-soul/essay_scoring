"""BLEU and BM25 helpers for classical text similarity."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Callable, Sequence

from nltk.stem import WordNetLemmatizer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from essay_scoring.classic_similarity.models import BleuResult
from essay_scoring.classic_similarity.preprocessing import filter_stopwords, lemmatize_tokens, tokenize_text

try:
    from rank_bm25 import BM25L as BM25

    _bm25_available = True
except ImportError:  # pragma: no cover
    _bm25_available = False
    BM25 = None


class BleuScorer:
    """Compute BLEU scores with optional text preprocessing."""

    def __init__(
        self,
        stop_words: set[str],
        lemmatizer: WordNetLemmatizer | None,
        smoothing_function: Callable | None,
    ) -> None:
        self.lemmatizer = lemmatizer
        self.frozen_stop_words = frozenset(stop_words)
        self.smoothing = smoothing_function or SmoothingFunction().method1

    @staticmethod
    @lru_cache(maxsize=1024)
    def _preprocess_bleu_text(
        text: str,
        lemmatizer: WordNetLemmatizer | None,
        stop_words: frozenset[str],
    ) -> tuple[str, ...]:
        """Tokenize, lemmatize, and filter stopwords for BLEU scoring."""

        tokens = tokenize_text(text)
        if lemmatizer:
            tokens = lemmatize_tokens(tokens)
        return filter_stopwords(tokens, stop_words)

    def _calculate_bleu(self, ref_tokens_list: list[list[str]], hyp_tokens: list[str], weights: tuple[float, ...]) -> float:
        """Calculate a single BLEU score with defensive error handling."""

        if not hyp_tokens or not any(ref_tokens_list):
            return 0.0
        try:
            return sentence_bleu(
                references=ref_tokens_list,
                hypothesis=hyp_tokens,
                weights=weights,
                smoothing_function=self.smoothing,
            )
        except ZeroDivisionError:
            logging.exception("BLEU calculation resulted in ZeroDivisionError.")
            return 0.0
        except Exception:
            logging.exception("Unexpected error during NLTK sentence_bleu calculation.")
            return 0.0

    def score_all_ngrams(self, references: str | Sequence[str], hypothesis: str, max_n: int = 4) -> BleuResult:
        """Compute cumulative BLEU-N scores up to max_n."""

        reference_list = [references] if isinstance(references, str) else list(references)
        if not hypothesis.strip() or not reference_list or not any(reference.strip() for reference in reference_list):
            return BleuResult(score=0.0, cumulative_ngram_scores=dict.fromkeys(range(1, max_n + 1), 0.0))

        hypothesis_tokens = list(BleuScorer._preprocess_bleu_text(hypothesis, self.lemmatizer, self.frozen_stop_words))
        reference_tokens = [
            list(BleuScorer._preprocess_bleu_text(reference, self.lemmatizer, self.frozen_stop_words))
            for reference in reference_list
        ]
        valid_references = [tokens for tokens in reference_tokens if tokens]
        if not valid_references:
            return BleuResult(score=0.0, cumulative_ngram_scores=dict.fromkeys(range(1, max_n + 1), 0.0))

        cumulative_scores: dict[int, float] = {}
        for n_value in range(1, max_n + 1):
            weights = tuple(1.0 / n_value for _ in range(n_value))
            cumulative_scores[n_value] = self._calculate_bleu(valid_references, hypothesis_tokens, weights)

        return BleuResult(score=cumulative_scores.get(max_n, 0.0), cumulative_ngram_scores=cumulative_scores)


def calculate_bm25(reference: str, hypothesis: str) -> float | None:
    """Calculate BM25 relevance between reference and hypothesis."""

    if not _bm25_available:
        return None
    try:
        tokenized_corpus = [list(tokenize_text(reference))]
        tokenized_query = list(tokenize_text(hypothesis))
        if not tokenized_corpus[0] or not tokenized_query:
            return 0.0

        bm25_calculator = BM25(tokenized_corpus)
        scores = bm25_calculator.get_scores(tokenized_query)
        return float(scores[0]) if scores is not None and len(scores) > 0 else 0.0
    except Exception:
        logging.exception("BM25 calculation failed for '%s...' vs '%s...'", reference[:50], hypothesis[:50])
        return None


__all__ = ["BM25", "BleuScorer", "_bm25_available", "calculate_bm25"]
