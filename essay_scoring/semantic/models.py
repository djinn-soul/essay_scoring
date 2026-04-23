"""Pydantic models for semantic similarity outputs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from essay_scoring.semantic.constants import METRIC_COSINE, METRIC_EUCLIDEAN, METRIC_MANHATTAN


class SimilarityScores(BaseModel):
    """Structured semantic similarity scores."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    cosine: float | None = Field(default=None, alias=METRIC_COSINE)
    euclidean: float | None = Field(default=None, alias=METRIC_EUCLIDEAN)
    manhattan: float | None = Field(default=None, alias=METRIC_MANHATTAN)


__all__ = ["SimilarityScores"]
