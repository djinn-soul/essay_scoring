"""Classical text similarity calculator and parallel worker helpers."""

from __future__ import annotations

import difflib
import logging
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Iterable

from rapidfuzz import fuzz as rapidfuzz_fuzz
from similarity.cosine import Cosine
from similarity.jaccard import Jaccard
from similarity.jarowinkler import JaroWinkler
from similarity.metric_lcs import MetricLCS
from similarity.normalized_levenshtein import NormalizedLevenshtein
from similarity.qgram import QGram

from essay_scoring.classic_similarity.bleu import BleuScorer, calculate_bm25
from essay_scoring.classic_similarity.preprocessing import (
    _ensure_nltk_data,
    get_default_lemmatizer,
    get_default_stopwords,
)
from essay_scoring.classic_similarity.tfidf import TFIDFCalculator
from essay_scoring.models import SimilarityCalculatorConfig, SimilarityMetrics, TfidfConfig

try:
    from fuzzywuzzy import fuzz as fuzzywuzzy_fuzz

    _fuzzywuzzy_available = True
except ImportError:  # pragma: no cover
    _fuzzywuzzy_available = False
    fuzzywuzzy_fuzz = None

NORMALIZED_LEVENSHTEIN = NormalizedLevenshtein()
JARO_WINKLER = JaroWinkler()
METRIC_LCS = MetricLCS()
QGRAM_2 = QGram(2)
QGRAM_3 = QGram(3)
QGRAM_4 = QGram(4)
SIM_COSINE_CHAR = Cosine(2)
SIM_JACCARD_CHAR = Jaccard(2)


class SimilarityCalculator:
    """Orchestrate classical similarity metrics for one or many text pairs."""

    def __init__(self, config: SimilarityCalculatorConfig | None = None) -> None:
        cfg = config or SimilarityCalculatorConfig()
        self.use_lemmatization = cfg.use_lemmatization
        self.use_stopwords = cfg.use_stopwords
        self.stop_words = set(cfg.custom_stop_words) if cfg.custom_stop_words is not None else get_default_stopwords()

        _ensure_nltk_data("punkt")
        if self.use_stopwords:
            _ensure_nltk_data("stopwords")
        if self.use_lemmatization:
            _ensure_nltk_data("wordnet")
            _ensure_nltk_data("omw-1.4")

        self.lemmatizer = get_default_lemmatizer() if self.use_lemmatization else None
        self.bleu_scorer = BleuScorer(stop_words=self.stop_words, lemmatizer=self.lemmatizer, smoothing_function=None)
        self.tfidf_calculator = TFIDFCalculator(
            use_lemmatization=self.use_lemmatization,
            use_stopwords=self.use_stopwords,
            stop_words=self.stop_words,
            tfidf_config=cfg.tfidf_config,
        )

    def calculate_single_pair(self, text1: str, text2: str) -> SimilarityMetrics:
        """Calculate the configured metrics for one text pair."""

        if not isinstance(text1, str) or not isinstance(text2, str):
            logging.warning("Invalid input types for similarity calculation. Both texts must be strings.")
            return SimilarityMetrics()

        raw_results: dict[str, float | None] = {}
        text1_lower, text2_lower = text1.lower(), text2.lower()

        try:
            seq_matcher = difflib.SequenceMatcher(None, text1_lower, text2_lower, autojunk=False)
            raw_results["ratio"] = seq_matcher.ratio()
            raw_results["normalized_levenshtein"] = NORMALIZED_LEVENSHTEIN.similarity(text1_lower, text2_lower)
            raw_results["jaro_winkler"] = JARO_WINKLER.similarity(text1_lower, text2_lower)
            raw_results["metric_lcs_similarity"] = 1.0 - METRIC_LCS.distance(text1_lower, text2_lower)
            raw_results["qgram2_distance"] = QGRAM_2.distance(text1_lower, text2_lower)
            raw_results["qgram3_distance"] = QGRAM_3.distance(text1_lower, text2_lower)
            raw_results["qgram4_similarity"] = QGRAM_4.distance(text1_lower, text2_lower)
            raw_results["cosine_char_2gram"] = SIM_COSINE_CHAR.similarity(text1_lower, text2_lower)
            raw_results["jaccard_char_2gram"] = SIM_JACCARD_CHAR.similarity(text1_lower, text2_lower)
        except Exception:
            logging.debug("Error during basic string similarity calculation.", exc_info=True)

        try:
            raw_results["rfuzz_ratio"] = rapidfuzz_fuzz.ratio(text1_lower, text2_lower) / 100.0
            raw_results["rfuzz_partial_ratio"] = rapidfuzz_fuzz.partial_ratio(text1_lower, text2_lower) / 100.0
            raw_results["rfuzz_token_set_ratio"] = rapidfuzz_fuzz.token_set_ratio(text1_lower, text2_lower) / 100.0
            raw_results["rfuzz_token_sort_ratio"] = rapidfuzz_fuzz.token_sort_ratio(text1_lower, text2_lower) / 100.0
            raw_results["rfuzz_wratio"] = rapidfuzz_fuzz.WRatio(text1_lower, text2_lower) / 100.0
            raw_results["rfuzz_qratio"] = rapidfuzz_fuzz.QRatio(text1_lower, text2_lower) / 100.0
        except Exception:
            logging.debug("Error during RapidFuzz calculation.", exc_info=True)

        if _fuzzywuzzy_available:
            try:
                raw_results["fz_uqratio"] = fuzzywuzzy_fuzz.UQRatio(text1_lower, text2_lower) / 100.0
                raw_results["fz_uwratio"] = fuzzywuzzy_fuzz.UWRatio(text1_lower, text2_lower) / 100.0
            except Exception:
                logging.debug("Error during FuzzyWuzzy calculation.", exc_info=True)

        try:
            raw_results["bleu_score"] = self.bleu_scorer.score_all_ngrams(text1, text2).score
        except Exception:
            logging.debug("Error calculating BLEU score.", exc_info=True)

        raw_results["bm25"] = calculate_bm25(text1, text2)
        raw_results.update(self.tfidf_calculator.calculate_metrics_pairwise(text1, text2))
        cleaned_results = {key: (None if isinstance(value, float) and math.isnan(value) else value) for key, value in raw_results.items()}
        return SimilarityMetrics(**cleaned_results)

    def calculate_multiple_pairs(
        self,
        text_pairs: Iterable[tuple[str, str]],
        max_workers: int | None = None,
    ) -> list[SimilarityMetrics]:
        """Calculate metrics for multiple pairs with worker processes."""

        text_pairs_list = list(text_pairs)
        if not text_pairs_list:
            return []

        default_tfidf_config = TfidfConfig()
        vectorizer_params = self.tfidf_calculator.vectorizer.get_params(deep=False)
        picklable_config = SimilarityCalculatorConfig(
            use_lemmatization=self.use_lemmatization,
            use_stopwords=self.use_stopwords,
            custom_stop_words=list(self.stop_words),
            tfidf_config=TfidfConfig(
                token_pattern=vectorizer_params.get("token_pattern") or default_tfidf_config.token_pattern,
                ngram_range=vectorizer_params.get("ngram_range", default_tfidf_config.ngram_range),
                max_df=vectorizer_params.get("max_df", default_tfidf_config.max_df),
                min_df=vectorizer_params.get("min_df", default_tfidf_config.min_df),
            ),
        )

        futures_map: dict[Any, int] = {}
        results_unordered: dict[int, SimilarityMetrics] = {}
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                for index, (text1, text2) in enumerate(text_pairs_list):
                    future = executor.submit(_worker_calculate_single_pair, picklable_config.model_dump(), text1, text2)
                    futures_map[future] = index

                for future in as_completed(futures_map):
                    index = futures_map[future]
                    try:
                        results_unordered[index] = future.result()
                    except Exception:
                        logging.exception("Worker process error for pair index %s", index)
                        results_unordered[index] = SimilarityMetrics()
        except Exception:
            logging.exception("Error occurred in ProcessPoolExecutor management")
            for index in range(len(text_pairs_list)):
                results_unordered.setdefault(index, SimilarityMetrics())

        return [results_unordered.get(index, SimilarityMetrics()) for index in range(len(text_pairs_list))]


def _worker_calculate_single_pair(config_dict: dict[str, Any], text1: str, text2: str) -> SimilarityMetrics:
    """Worker entrypoint for parallel classical similarity calculation."""

    try:
        config = SimilarityCalculatorConfig(**config_dict)
    except Exception:
        logging.exception("Worker failed to reconstruct SimilarityCalculatorConfig from dict. Using default config.")
        config = SimilarityCalculatorConfig()
    return SimilarityCalculator(config=config).calculate_single_pair(text1, text2)


__all__ = [
    "JARO_WINKLER",
    "METRIC_LCS",
    "NORMALIZED_LEVENSHTEIN",
    "QGRAM_2",
    "QGRAM_3",
    "QGRAM_4",
    "SIM_COSINE_CHAR",
    "SIM_JACCARD_CHAR",
    "SimilarityCalculator",
    "_fuzzywuzzy_available",
    "_worker_calculate_single_pair",
    "fuzzywuzzy_fuzz",
]
