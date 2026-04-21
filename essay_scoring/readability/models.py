"""Readability data models."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator

COUNT_FIELD_NAMES = (
    "difficult_words",
    "sentence_count",
    "syllable_count",
    "lexicon_count",
)
SCORE_FIELD_NAMES = (
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "smog_index",
    "gunning_fog",
    "dale_chall",
    "automated_readability_index",
    "coleman_liau_index",
    "linsear_write_formula",
    "avg_sentence_length",
)


class BaseReadabilityMetrics(BaseModel):
    """Shared readability feature schema."""

    flesch_reading_ease: float = Field(..., description="Flesch Reading Ease score. Higher is easier.")
    flesch_kincaid_grade: float = Field(..., description="Flesch-Kincaid Grade Level.")
    smog_index: float = Field(..., description="SMOG Index. Estimates years of education needed.")
    gunning_fog: float = Field(..., description="Gunning Fog Index.")
    dale_chall: float = Field(..., description="Dale-Chall Readability Score.")
    automated_readability_index: float = Field(..., description="Automated Readability Index (ARI).")
    coleman_liau_index: float = Field(..., description="Coleman-Liau Index.")
    linsear_write_formula: float = Field(..., description="Linsear Write Formula.")
    difficult_words: int = Field(..., ge=0, description="Count of words considered difficult.")
    sentence_count: int = Field(..., ge=0, description="Total number of sentences.")
    avg_sentence_length: float = Field(..., ge=0.0, description="Average words per sentence.")
    syllable_count: int = Field(..., ge=0, description="Total number of syllables.")
    lexicon_count: int = Field(..., ge=0, description="Total words with punctuation removed.")

    @field_validator(*COUNT_FIELD_NAMES, mode="before")
    @classmethod
    def ensure_integer_counts(cls, value: float) -> int:
        """Convert count metrics to integers and reject non-finite values."""

        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                msg = f"Count metric cannot be NaN or infinity, got {value}"
                raise ValueError(msg)
            return round(value)
        if isinstance(value, int):
            return value
        raise TypeError(f"Count metric must be a number (int or float), got {type(value)}")  # pragma: no cover

    @field_validator(*SCORE_FIELD_NAMES, mode="before")
    @classmethod
    def ensure_float_scores(cls, value: float) -> float:
        """Convert score metrics to floats and reject non-finite values."""

        if not isinstance(value, (int, float)):
            msg = f"Score metric must be a number, got {type(value)}"
            raise TypeError(msg)
        if math.isnan(value) or math.isinf(value):
            msg = f"Score metric cannot be NaN or infinity, got {value}"
            raise ValueError(msg)
        return float(value)


class ReadabilityMetricsRaw(BaseReadabilityMetrics):
    """Raw readability metrics for a text."""


class ReadabilityMetricsNormalized(BaseReadabilityMetrics):
    """Normalized readability metrics for a text corpus."""

    difficult_words: float = Field(..., description="Normalized count of difficult words.")
    sentence_count: float = Field(..., description="Normalized count of sentences.")
    avg_sentence_length: float = Field(..., description="Normalized average words per sentence.")
    syllable_count: float = Field(..., description="Normalized total number of syllables.")
    lexicon_count: float = Field(..., description="Normalized total words with punctuation removed.")


class MetricDifferencesRaw(BaseModel):
    """Absolute differences between two raw readability metric sets."""

    flesch_reading_ease: float = Field(..., ge=0.0)
    flesch_kincaid_grade: float = Field(..., ge=0.0)
    smog_index: float = Field(..., ge=0.0)
    gunning_fog: float = Field(..., ge=0.0)
    dale_chall: float = Field(..., ge=0.0)
    automated_readability_index: float = Field(..., ge=0.0)
    coleman_liau_index: float = Field(..., ge=0.0)
    linsear_write_formula: float = Field(..., ge=0.0)
    difficult_words: float = Field(..., ge=0.0)
    sentence_count: float = Field(..., ge=0.0)
    avg_sentence_length: float = Field(..., ge=0.0)
    syllable_count: float = Field(..., ge=0.0)
    lexicon_count: float = Field(..., ge=0.0)


class ReadabilityAnalysisResult(BaseModel):
    """Full readability comparison result between student and model texts."""

    student_text_raw_metrics: ReadabilityMetricsRaw
    model_text_raw_metrics: ReadabilityMetricsRaw
    raw_metric_differences: MetricDifferencesRaw
    student_text_normalized_metrics: ReadabilityMetricsNormalized | None = None
    model_text_normalized_metrics: ReadabilityMetricsNormalized | None = None
    euclidean_distance_normalized: float | None = None
    manhattan_distance_normalized: float | None = None


__all__ = [
    "BaseReadabilityMetrics",
    "COUNT_FIELD_NAMES",
    "MetricDifferencesRaw",
    "ReadabilityAnalysisResult",
    "ReadabilityMetricsNormalized",
    "ReadabilityMetricsRaw",
    "SCORE_FIELD_NAMES",
]
