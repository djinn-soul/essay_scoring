"""Readability metric calculation helpers."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import textstat
from numpy.linalg import norm as np_norm
from sklearn.preprocessing import StandardScaler

from essay_scoring.readability.models import (
    BaseReadabilityMetrics,
    MetricDifferencesRaw,
    ReadabilityMetricsNormalized,
    ReadabilityMetricsRaw,
)

logger = logging.getLogger(__name__)


def build_zero_raw_metrics() -> ReadabilityMetricsRaw:
    """Return a zero-valued readability metrics object."""

    return ReadabilityMetricsRaw(
        flesch_reading_ease=0.0,
        flesch_kincaid_grade=0.0,
        smog_index=0.0,
        gunning_fog=0.0,
        dale_chall=0.0,
        automated_readability_index=0.0,
        coleman_liau_index=0.0,
        linsear_write_formula=0.0,
        difficult_words=0,
        sentence_count=0,
        avg_sentence_length=0.0,
        syllable_count=0,
        lexicon_count=0,
    )


def get_readability_metrics(text: str) -> ReadabilityMetricsRaw:
    """Compute raw readability metrics for a text using `textstat`."""

    if not isinstance(text, str):
        msg = "Input 'text' must be a string."
        raise TypeError(msg)
    if not text.strip():
        logger.warning("Input text is empty or whitespace only. Returning default zero metrics.")
        return build_zero_raw_metrics()

    raw_metrics_dict = {
        "flesch_reading_ease": textstat.flesch_reading_ease(text),  # type: ignore[attr-defined]
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),  # type: ignore[attr-defined]
        "smog_index": textstat.smog_index(text),  # type: ignore[attr-defined]
        "gunning_fog": textstat.gunning_fog(text),  # type: ignore[attr-defined]
        "dale_chall": textstat.dale_chall_readability_score(text),  # type: ignore[attr-defined]
        "automated_readability_index": textstat.automated_readability_index(text),  # type: ignore[attr-defined]
        "coleman_liau_index": textstat.coleman_liau_index(text),  # type: ignore[attr-defined]
        "linsear_write_formula": textstat.linsear_write_formula(text),  # type: ignore[attr-defined]
        "difficult_words": textstat.difficult_words(text),  # type: ignore[attr-defined]
        "sentence_count": textstat.sentence_count(text),  # type: ignore[attr-defined]
        "avg_sentence_length": textstat.avg_sentence_length(text),  # type: ignore[attr-defined]
        "syllable_count": textstat.syllable_count(text),  # type: ignore[attr-defined]
        "lexicon_count": textstat.lexicon_count(text, removepunct=True),  # type: ignore[attr-defined]
    }
    return ReadabilityMetricsRaw(**raw_metrics_dict)


def normalize_metrics(metrics_list: list[ReadabilityMetricsRaw]) -> list[ReadabilityMetricsNormalized]:
    """Standardize readability metrics across a corpus."""

    if not metrics_list:
        return []
    if not all(isinstance(metric, ReadabilityMetricsRaw) for metric in metrics_list):
        msg = "All items in metrics_list must be ReadabilityMetricsRaw instances."
        raise TypeError(msg)

    keys = list(ReadabilityMetricsRaw.model_fields.keys())
    matrix = np.array([[getattr(metric, key) for key in keys] for metric in metrics_list], dtype=float)
    normalized_matrix = np.zeros_like(matrix, dtype=float) if matrix.shape[0] == 1 else StandardScaler().fit_transform(matrix)
    return [ReadabilityMetricsNormalized(**dict(zip(keys, row, strict=True))) for row in normalized_matrix]


def _to_numeric_arrays(
    metrics1: BaseReadabilityMetrics,
    metrics2: BaseReadabilityMetrics,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert two readability models into aligned numeric arrays."""

    if not isinstance(metrics1, BaseReadabilityMetrics) or not isinstance(metrics2, BaseReadabilityMetrics):
        msg = "Inputs must be instances of a BaseReadabilityMetrics model."
        raise TypeError(msg)
    keys = list(BaseReadabilityMetrics.model_fields.keys())
    return (
        np.array([getattr(metrics1, key) for key in keys], dtype=float),
        np.array([getattr(metrics2, key) for key in keys], dtype=float),
    )


def calculate_euclidean_distance(
    metrics1: BaseReadabilityMetrics,
    metrics2: BaseReadabilityMetrics,
) -> float:
    """Compute Euclidean distance between two readability vectors."""

    arr1, arr2 = _to_numeric_arrays(metrics1, metrics2)
    return float(np_norm(arr1 - arr2))


def calculate_manhattan_distance(
    metrics1: BaseReadabilityMetrics,
    metrics2: BaseReadabilityMetrics,
) -> float:
    """Compute Manhattan distance between two readability vectors."""

    arr1, arr2 = _to_numeric_arrays(metrics1, metrics2)
    return float(np.abs(arr1 - arr2).sum())


def compare_raw_metrics_absolute_diff(
    metrics1: ReadabilityMetricsRaw,
    metrics2: ReadabilityMetricsRaw,
) -> MetricDifferencesRaw:
    """Compute absolute differences between two raw readability metric sets."""

    if not isinstance(metrics1, ReadabilityMetricsRaw) or not isinstance(metrics2, ReadabilityMetricsRaw):
        msg = "Inputs must be ReadabilityMetricsRaw instances for raw comparison."
        raise TypeError(msg)
    metrics1_dict = metrics1.model_dump()
    metrics2_dict = metrics2.model_dump()
    differences_dict = {key: abs(metrics1_dict[key] - metrics2_dict[key]) for key in metrics1_dict}
    return MetricDifferencesRaw(**differences_dict)


def coerce_corpus_metrics(text_item: str) -> ReadabilityMetricsRaw:
    """Return raw metrics for a corpus item, falling back to zero metrics for invalid items."""

    if not isinstance(text_item, str) or not text_item.strip():
        logger.warning("Corpus text is invalid or empty. Using default zero metrics.")
        return build_zero_raw_metrics()
    try:
        return get_readability_metrics(text_item)
    except Exception:
        logger.exception("Could not compute readability metrics for a corpus item. Using default zero metrics.")
        return build_zero_raw_metrics()


__all__ = [
    "build_zero_raw_metrics",
    "calculate_euclidean_distance",
    "calculate_manhattan_distance",
    "coerce_corpus_metrics",
    "compare_raw_metrics_absolute_diff",
    "get_readability_metrics",
    "normalize_metrics",
]
