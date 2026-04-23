"""Standalone example runner for classical text similarity."""

from __future__ import annotations

import logging
import os

from essay_scoring.classic_similarity.calculator import SimilarityCalculator
from essay_scoring.models import SimilarityCalculatorConfig, SimilarityMetrics, TfidfConfig


def run_classic_similarity_example() -> dict[str, SimilarityMetrics | list[SimilarityMetrics]]:
    """Run the standalone classical similarity examples."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(processName)s - %(module)s - %(message)s")
    config = SimilarityCalculatorConfig(
        use_lemmatization=True,
        use_stopwords=True,
        custom_stop_words=["example", "custom"],
        tfidf_config=TfidfConfig(min_df=1, ngram_range=(1, 1)),
    )
    calculator = SimilarityCalculator(config=config)

    original_text = "The quick brown fox jumps over the lazy dog, an iconic pangram."
    compare_text_similar = "A fast brown fox leaped over a sleepy dog; this is a well-known sentence."
    compare_text_different = "This sentence is completely unrelated and discusses apples and oranges."
    empty_text = ""
    num_workers = min(4, os.cpu_count() or 1) if os.cpu_count() else 2
    parallel_pairs = [
        (original_text, compare_text_similar),
        ("The cat sat on the mat.", "A feline was resting upon a rug."),
        (original_text, compare_text_different),
    ]

    print("\n--- Single Pair Calculation Example ---")
    similar_metrics = calculator.calculate_single_pair(original_text, compare_text_similar)
    different_metrics = calculator.calculate_single_pair(original_text, compare_text_different)
    empty_metrics = calculator.calculate_single_pair(original_text, empty_text)
    parallel_metrics = calculator.calculate_multiple_pairs(parallel_pairs, max_workers=num_workers)
    print("\n--- Example Script Finished ---")
    return {
        "similar": similar_metrics,
        "different": different_metrics,
        "empty": empty_metrics,
        "parallel": parallel_metrics,
    }


__all__ = ["run_classic_similarity_example"]
