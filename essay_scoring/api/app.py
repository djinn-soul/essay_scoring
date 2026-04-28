"""FastAPI application for essay scoring."""

from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.routing import APIRoute

from essay_scoring.api.dependencies import ScoreEssayService, get_score_service
from essay_scoring.api.schemas import HealthResponse, ScoreRequest
from essay_scoring.api.ui import router as ui_router
from essay_scoring.models import EssayScores

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Essay Scoring API",
        version="0.1.0",
        description="HTTP API for scoring student essays against reference answers.",
    )
    application.include_router(ui_router)

    @application.middleware("http")
    async def log_requests(request: Request, call_next: APIRoute) -> Response:
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s → %d (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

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
        logger.info(
            "Scoring request received: essay=%d chars, reference=%d chars",
            len(request.essay),
            len(request.reference),
        )
        result = score_service(request.essay, request.reference)
        logger.info(
            "Scoring complete: semantic=%.3f, pos=%.3f, keyword_coverage=%.3f",
            result.semantic_score or 0.0,
            result.pos_score or 0.0,
            result.keyword_matcher.keyword_coverage_score,
        )
        return result

    return application


app = create_app()
