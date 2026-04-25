"""Request and response models for the essay scoring API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScoreRequest(BaseModel):
    """Request payload for scoring a student essay against a reference text."""

    essay: str = Field(..., min_length=1, description="Student essay text to evaluate.")
    reference: str = Field(..., min_length=1, description="Reference or model answer text.")

    model_config = ConfigDict(extra="forbid")

    @field_validator("essay", "reference")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        """Reject whitespace-only text inputs."""

        stripped_value = value.strip()
        if not stripped_value:
            msg = "Value must not be blank."
            raise ValueError(msg)
        return stripped_value


class HealthResponse(BaseModel):
    """Simple service health payload."""

    status: str = Field(default="ok", description="Service health status.")
    service: str = Field(default="essay-scoring-api", description="Service identifier.")

    model_config = ConfigDict(extra="forbid")
