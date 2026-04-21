"""Tests for the CLI and compatibility shims."""

from __future__ import annotations

import importlib

from essay_scoring.models import (
    EssayScores,
    GraphSimilarityOutput,
    KeywordMatcherScore,
    SimilarityMetrics,
    SinglePairAnalysisResult,
)


def build_scores() -> EssayScores:
    """Create a minimal valid essay score payload."""

    return EssayScores(
        semantic_score=0.5,
        similarity_metrics=SimilarityMetrics(),
        text_score=SinglePairAnalysisResult(graph_similarity=GraphSimilarityOutput(similarity_score=1.0)),
        keyword_matcher=KeywordMatcherScore(
            keywords_from_a_count=1,
            matched_keyword_count=1,
            keyword_coverage_score=1.0,
            vocabulary_cosine_similarity=1.0,
        ),
        pos_score=1.0,
    )


def test_cli_main_uses_defaults_and_logs(monkeypatch, caplog) -> None:
    """The CLI should score the default sample pair and log the result."""

    from essay_scoring import cli

    captured: dict[str, str] = {}

    def fake_score_essay(*, essay: str, reference: str) -> EssayScores:
        captured["essay"] = essay
        captured["reference"] = reference
        return build_scores()

    monkeypatch.setattr(cli, "score_essay", fake_score_essay)

    with caplog.at_level("INFO"):
        result = cli.main()

    assert result.semantic_score == 0.5
    assert captured == {
        "essay": cli.DEFAULT_ESSAY,
        "reference": cli.DEFAULT_REFERENCE,
    }
    assert "Essay scores:" in caplog.text


def test_package_and_root_shims_export_same_functions() -> None:
    """Root shims should continue exporting the package entrypoints."""

    package_module = importlib.import_module("essay_scoring")
    root_main = importlib.import_module("main")
    root_score = importlib.import_module("score")

    assert package_module.main is root_main.main
    assert package_module.score_essay is root_score.score_essay
