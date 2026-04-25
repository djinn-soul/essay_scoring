"""Tests for the FastAPI service layer."""

from __future__ import annotations

from fastapi.testclient import TestClient

from essay_scoring.api import app, create_app
from essay_scoring.api.dependencies import get_score_service
from essay_scoring.models import (
    AMRScores,
    CharEqualityScore,
    EssayScores,
    GraphSimilarityOutput,
    KeywordMatcherScore,
    OverlapCoefficient,
    PlagiarismScore,
    SimilarityMetrics,
    SinglePairAnalysisResult,
    SorensenDiceCoefficient,
)


def build_sample_scores() -> EssayScores:
    """Return a deterministic score payload for API tests."""

    return EssayScores(
        semantic_score=0.91,
        similarity_metrics=SimilarityMetrics(),
        text_score=SinglePairAnalysisResult(
            graph_similarity=GraphSimilarityOutput(similarity_score=1.0, subgraph_nodes=2, subgraph_edges=1),
            plagiarism_score=PlagiarismScore(overlap_percentage=0.25),
            overlap_coefficient=OverlapCoefficient(coefficient=0.5),
            dice_coefficient=SorensenDiceCoefficient(coefficient=0.4),
            char_equality_score=CharEqualityScore(score=0.2),
        ),
        keyword_matcher=KeywordMatcherScore(
            keywords_from_a_count=4,
            matched_keyword_count=3,
            keyword_coverage_score=0.75,
            vocabulary_cosine_similarity=0.8,
        ),
        pos_score=0.6,
        amr_scores=AMRScores(smatch_fscore=0.7),
    )


def test_api_exports_app_factory() -> None:
    """The API package should export the global app and app factory."""

    created_app = create_app()

    assert app.title == "Essay Scoring API"
    assert created_app.title == "Essay Scoring API"


def test_healthcheck_returns_ok() -> None:
    """The health endpoint should return a small liveness payload."""

    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "essay-scoring-api"}


def test_score_endpoint_uses_overridden_scoring_service() -> None:
    """The score endpoint should delegate to the configured scoring service."""

    seen_payloads: list[tuple[str, str]] = []

    def fake_score_service(essay: str, reference: str) -> EssayScores:
        seen_payloads.append((essay, reference))
        return build_sample_scores()

    app.dependency_overrides[get_score_service] = lambda: fake_score_service
    client = TestClient(app)

    response = client.post("/score", json={"essay": " Student answer ", "reference": " Model answer "})

    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert seen_payloads == [("Student answer", "Model answer")]
    assert response.json()["semantic_score"] == 0.91
    assert response.json()["keyword_matcher"]["matched_keyword_count"] == 3
    assert response.json()["amr_scores"]["smatch_fscore"] == 0.7


def test_score_endpoint_rejects_invalid_payloads() -> None:
    """The score endpoint should validate missing and blank text inputs."""

    client = TestClient(app)

    blank_response = client.post("/score", json={"essay": "   ", "reference": "ok"})
    missing_response = client.post("/score", json={"essay": "ok"})

    assert blank_response.status_code == 422
    assert "Value must not be blank." in blank_response.text
    assert missing_response.status_code == 422
    assert "reference" in missing_response.text
