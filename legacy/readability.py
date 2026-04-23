"""Compatibility wrapper for packaged readability utilities."""

from essay_scoring.readability import (
    BaseReadabilityMetrics,
    MetricDifferencesRaw,
    ReadabilityAnalysisResult,
    ReadabilityMetricsNormalized,
    ReadabilityMetricsRaw,
    build_zero_raw_metrics,
    calculate_euclidean_distance,
    calculate_manhattan_distance,
    coerce_corpus_metrics,
    compare_raw_metrics_absolute_diff,
    get_readability_metrics,
    normalize_metrics,
    perform_readability_analysis,
    run_readability_example,
)

__all__ = [
    "BaseReadabilityMetrics",
    "MetricDifferencesRaw",
    "ReadabilityAnalysisResult",
    "ReadabilityMetricsNormalized",
    "ReadabilityMetricsRaw",
    "build_zero_raw_metrics",
    "calculate_euclidean_distance",
    "calculate_manhattan_distance",
    "coerce_corpus_metrics",
    "compare_raw_metrics_absolute_diff",
    "get_readability_metrics",
    "normalize_metrics",
    "perform_readability_analysis",
    "run_readability_example",
]

if __name__ == "__main__":  # pragma: no cover
    run_readability_example()
