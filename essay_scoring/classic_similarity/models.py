"""Local models for classical text similarity helpers."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class BleuResult(BaseModel):
    """BLEU score output with optional cumulative n-gram scores."""

    score: float = Field(..., ge=0.0, le=1.0)
    cumulative_ngram_scores: dict[int, float] | None = Field(default=None)

    @field_validator("cumulative_ngram_scores")
    @classmethod
    def check_ngram_scores(cls, value: dict[int, float] | None) -> dict[int, float] | None:
        """Validate cumulative n-gram scores are bounded."""

        if value is not None:
            for score in value.values():
                if not (0.0 <= score <= 1.0):
                    raise ValueError("Cumulative n-gram scores must be between 0.0 and 1.0")
        return value


__all__ = ["BleuResult"]
