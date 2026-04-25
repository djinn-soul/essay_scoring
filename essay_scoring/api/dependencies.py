"""Dependency providers for the essay scoring API."""

from __future__ import annotations

from collections.abc import Callable

from essay_scoring.models import EssayScores
from essay_scoring.scoring.orchestrator import score_essay

ScoreEssayService = Callable[[str, str], EssayScores]


def get_score_service() -> ScoreEssayService:
    """Return the concrete essay-scoring callable used by the API."""

    return score_essay
