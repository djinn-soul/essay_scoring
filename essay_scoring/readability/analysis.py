"""Readability analysis orchestration and example runner."""

from __future__ import annotations

import logging

from essay_scoring.readability.metrics import (
    calculate_euclidean_distance,
    calculate_manhattan_distance,
    coerce_corpus_metrics,
    compare_raw_metrics_absolute_diff,
    get_readability_metrics,
    normalize_metrics,
)
from essay_scoring.readability.models import ReadabilityAnalysisResult, ReadabilityMetricsRaw

logger = logging.getLogger(__name__)


def perform_readability_analysis(
    student_text: str,
    model_text: str,
    additional_texts_for_corpus: list[str] | None = None,
) -> ReadabilityAnalysisResult:
    """Compare student and model readability metrics and normalize across a corpus."""

    student_metrics_raw = get_readability_metrics(student_text)
    model_metrics_raw = get_readability_metrics(model_text)
    raw_differences = compare_raw_metrics_absolute_diff(student_metrics_raw, model_metrics_raw)

    corpus_texts = [student_text, model_text]
    if additional_texts_for_corpus:
        corpus_texts.extend(additional_texts_for_corpus)

    corpus_raw_metrics = [coerce_corpus_metrics(text_item) for text_item in corpus_texts]
    corpus_normalized_metrics = normalize_metrics(corpus_raw_metrics)
    norm_student_metrics = corpus_normalized_metrics[0] if len(corpus_normalized_metrics) >= 2 else None
    norm_model_metrics = corpus_normalized_metrics[1] if len(corpus_normalized_metrics) >= 2 else None
    euclidean_distance = None
    manhattan_distance = None
    if norm_student_metrics is not None and norm_model_metrics is not None:
        euclidean_distance = calculate_euclidean_distance(norm_student_metrics, norm_model_metrics)
        manhattan_distance = calculate_manhattan_distance(norm_student_metrics, norm_model_metrics)

    return ReadabilityAnalysisResult(
        student_text_raw_metrics=student_metrics_raw,
        model_text_raw_metrics=model_metrics_raw,
        raw_metric_differences=raw_differences,
        student_text_normalized_metrics=norm_student_metrics,
        model_text_normalized_metrics=norm_model_metrics,
        euclidean_distance_normalized=euclidean_distance,
        manhattan_distance_normalized=manhattan_distance,
    )


def run_readability_example() -> ReadabilityAnalysisResult:
    """Run the packaged readability example and print a compact summary."""

    student_text = (
        "Education is the passport to the future, for tomorrow belongs to "
        "those who prepare for it today. The journey of learning is lifelong."
    )
    model_text = (
        "The future belongs to those who prepare for it today; "
        "education is their passport. Learning is a continuous voyage."
    )
    additional_corpus_texts = [
        "This is a very simple and short text. It has few words. Reading is easy.",
        "Academic prose often uses denser vocabulary and longer sentences.",
        "Another example to provide variance for the scaler.",
    ]
    result = perform_readability_analysis(
        student_text,
        model_text,
        additional_texts_for_corpus=additional_corpus_texts,
    )
    print("Readability analysis example completed.")
    for key in ReadabilityMetricsRaw.model_fields:
        print(key, getattr(result.raw_metric_differences, key))
    return result


__all__ = ["perform_readability_analysis", "run_readability_example"]
