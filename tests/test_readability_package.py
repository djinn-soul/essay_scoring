"""Tests for the packaged readability module."""

from __future__ import annotations

import math

import pytest

import essay_scoring.readability as readability
import essay_scoring.readability.analysis as readability_analysis
import essay_scoring.readability.metrics as readability_metrics
from essay_scoring.readability.models import (
    BaseReadabilityMetrics,
    MetricDifferencesRaw,
    ReadabilityAnalysisResult,
    ReadabilityMetricsNormalized,
    ReadabilityMetricsRaw,
)


def test_readability_exports_are_wired_to_package_modules() -> None:
    """The readability package should export the packaged implementations."""

    assert readability.perform_readability_analysis is readability_analysis.perform_readability_analysis
    assert readability.get_readability_metrics is readability_metrics.get_readability_metrics
    assert readability.ReadabilityMetricsRaw is ReadabilityMetricsRaw


def test_readability_models_validate_numeric_inputs() -> None:
    """Readability models should coerce good numeric inputs and reject bad ones."""

    metrics = ReadabilityMetricsRaw(
        flesch_reading_ease=1,
        flesch_kincaid_grade=2,
        smog_index=3,
        gunning_fog=4,
        dale_chall=5,
        automated_readability_index=6,
        coleman_liau_index=7,
        linsear_write_formula=8,
        difficult_words=1.2,
        sentence_count=2,
        avg_sentence_length=9,
        syllable_count=3.1,
        lexicon_count=4,
    )
    assert metrics.difficult_words == 1
    assert metrics.syllable_count == 3
    assert isinstance(metrics.flesch_reading_ease, float)

    with pytest.raises(Exception):
        ReadabilityMetricsRaw(
            flesch_reading_ease=float("nan"),
            flesch_kincaid_grade=2,
            smog_index=3,
            gunning_fog=4,
            dale_chall=5,
            automated_readability_index=6,
            coleman_liau_index=7,
            linsear_write_formula=8,
            difficult_words=1,
            sentence_count=2,
            avg_sentence_length=9,
            syllable_count=3,
            lexicon_count=4,
        )

    with pytest.raises(Exception):
        BaseReadabilityMetrics.ensure_integer_counts(float("inf"))

    with pytest.raises(Exception):
        BaseReadabilityMetrics.ensure_integer_counts("bad")  # type: ignore[arg-type]

    with pytest.raises(Exception):
        BaseReadabilityMetrics.ensure_float_scores("bad")  # type: ignore[arg-type]


def test_get_and_normalize_readability_metrics(monkeypatch) -> None:
    """Metric collection and normalization should cover empty, normal, and type-guard paths."""

    monkeypatch.setattr(readability_metrics.textstat, "flesch_reading_ease", lambda text: 1)
    monkeypatch.setattr(readability_metrics.textstat, "flesch_kincaid_grade", lambda text: 2)
    monkeypatch.setattr(readability_metrics.textstat, "smog_index", lambda text: 3)
    monkeypatch.setattr(readability_metrics.textstat, "gunning_fog", lambda text: 4)
    monkeypatch.setattr(readability_metrics.textstat, "dale_chall_readability_score", lambda text: 5)
    monkeypatch.setattr(readability_metrics.textstat, "automated_readability_index", lambda text: 6)
    monkeypatch.setattr(readability_metrics.textstat, "coleman_liau_index", lambda text: 7)
    monkeypatch.setattr(readability_metrics.textstat, "linsear_write_formula", lambda text: 8)
    monkeypatch.setattr(readability_metrics.textstat, "difficult_words", lambda text: 9)
    monkeypatch.setattr(readability_metrics.textstat, "sentence_count", lambda text: 10)
    monkeypatch.setattr(readability_metrics.textstat, "avg_sentence_length", lambda text: 11)
    monkeypatch.setattr(readability_metrics.textstat, "syllable_count", lambda text: 12)
    monkeypatch.setattr(readability_metrics.textstat, "lexicon_count", lambda text, removepunct=True: 13)

    zero_metrics = readability_metrics.get_readability_metrics("   ")
    assert zero_metrics == readability_metrics.build_zero_raw_metrics()

    metrics = readability_metrics.get_readability_metrics("Example text")
    assert metrics.lexicon_count == 13

    with pytest.raises(TypeError):
        readability_metrics.get_readability_metrics(7)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        readability_metrics.normalize_metrics([object()])  # type: ignore[list-item]

    assert readability_metrics.normalize_metrics([]) == []
    single_norm = readability_metrics.normalize_metrics([metrics])
    assert single_norm == [ReadabilityMetricsNormalized(**{key: 0.0 for key in ReadabilityMetricsRaw.model_fields})]

    second_metrics = ReadabilityMetricsRaw(
        flesch_reading_ease=2,
        flesch_kincaid_grade=3,
        smog_index=4,
        gunning_fog=5,
        dale_chall=6,
        automated_readability_index=7,
        coleman_liau_index=8,
        linsear_write_formula=9,
        difficult_words=10,
        sentence_count=11,
        avg_sentence_length=12,
        syllable_count=13,
        lexicon_count=14,
    )
    multi_norm = readability_metrics.normalize_metrics([metrics, second_metrics])
    assert len(multi_norm) == 2
    assert math.isclose(multi_norm[0].flesch_reading_ease, -1.0, rel_tol=1e-9)
    assert math.isclose(multi_norm[1].flesch_reading_ease, 1.0, rel_tol=1e-9)


def test_distance_and_difference_helpers(monkeypatch) -> None:
    """Distance and difference helpers should cover nominal and type-guard paths."""

    metrics1 = readability_metrics.build_zero_raw_metrics()
    metrics2 = ReadabilityMetricsRaw(
        flesch_reading_ease=1,
        flesch_kincaid_grade=1,
        smog_index=1,
        gunning_fog=1,
        dale_chall=1,
        automated_readability_index=1,
        coleman_liau_index=1,
        linsear_write_formula=1,
        difficult_words=1,
        sentence_count=1,
        avg_sentence_length=1,
        syllable_count=1,
        lexicon_count=1,
    )

    assert readability_metrics.calculate_euclidean_distance(metrics1, metrics2) == pytest.approx(13**0.5)
    assert readability_metrics.calculate_manhattan_distance(metrics1, metrics2) == 13.0
    diffs = readability_metrics.compare_raw_metrics_absolute_diff(metrics1, metrics2)
    assert isinstance(diffs, MetricDifferencesRaw)
    assert diffs.lexicon_count == 1.0

    with pytest.raises(TypeError):
        readability_metrics.calculate_euclidean_distance(metrics1, object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        readability_metrics.calculate_manhattan_distance(object(), metrics2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        readability_metrics.compare_raw_metrics_absolute_diff(metrics1, object())  # type: ignore[arg-type]


def test_corpus_coercion_analysis_and_example(monkeypatch, capsys) -> None:
    """Analysis helpers should handle invalid corpus items and drive the example runner."""

    metrics_zero = readability_metrics.build_zero_raw_metrics()
    metrics_one = ReadabilityMetricsRaw(
        flesch_reading_ease=1,
        flesch_kincaid_grade=1,
        smog_index=1,
        gunning_fog=1,
        dale_chall=1,
        automated_readability_index=1,
        coleman_liau_index=1,
        linsear_write_formula=1,
        difficult_words=1,
        sentence_count=1,
        avg_sentence_length=1,
        syllable_count=1,
        lexicon_count=1,
    )

    monkeypatch.setattr(
        readability_analysis,
        "get_readability_metrics",
        lambda text: (_ for _ in ()).throw(RuntimeError("boom")) if text == "bad" else metrics_one,
    )
    monkeypatch.setattr(
        readability_metrics,
        "get_readability_metrics",
        lambda text: (_ for _ in ()).throw(RuntimeError("boom")) if text == "bad" else metrics_one,
    )

    assert readability_metrics.coerce_corpus_metrics("") == metrics_zero
    assert readability_metrics.coerce_corpus_metrics("bad") == metrics_zero
    assert readability_metrics.coerce_corpus_metrics("ok") == metrics_one

    monkeypatch.setattr(readability_analysis, "get_readability_metrics", lambda text: metrics_one if text != "student" else metrics_zero)
    result = readability_analysis.perform_readability_analysis(
        "student",
        "model",
        additional_texts_for_corpus=["", "bad", "ok"],
    )
    assert isinstance(result, ReadabilityAnalysisResult)
    assert result.student_text_raw_metrics == metrics_zero
    assert result.model_text_raw_metrics == metrics_one
    assert result.euclidean_distance_normalized is not None
    assert result.manhattan_distance_normalized is not None

    monkeypatch.setattr(
        readability_analysis,
        "perform_readability_analysis",
        lambda *args, **kwargs: ReadabilityAnalysisResult(
            student_text_raw_metrics=metrics_zero,
            model_text_raw_metrics=metrics_one,
            raw_metric_differences=MetricDifferencesRaw(**{key: 1.0 for key in MetricDifferencesRaw.model_fields}),
        ),
    )
    example_result = readability_analysis.run_readability_example()
    assert isinstance(example_result, ReadabilityAnalysisResult)
    output = capsys.readouterr().out
    assert "Readability analysis example completed." in output
    assert "flesch_reading_ease 1.0" in output
