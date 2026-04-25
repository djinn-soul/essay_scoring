"""FastAPI application for essay scoring."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI

from essay_scoring.api.dependencies import ScoreEssayService, get_score_service
from essay_scoring.api.schemas import HealthResponse, ScoreRequest
from essay_scoring.models import EssayScores


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    application = FastAPI(
        title="Essay Scoring API",
        version="0.1.0",
        description="HTTP API for scoring student essays against reference answers.",
    )

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def healthcheck() -> HealthResponse:
        """Return a simple liveness response."""

        return HealthResponse()

    @application.post("/score", response_model=EssayScores, tags=["scoring"])
    def score(
        request: ScoreRequest,
        score_service: Annotated[ScoreEssayService, Depends(get_score_service)],
    ) -> EssayScores:
        """Score an essay/reference pair and return the structured scoring payload."""

        return score_service(request.essay, request.reference)

    return application


app = create_app()
