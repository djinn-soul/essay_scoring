"""Configuration schema models."""

from __future__ import annotations

from typing import Literal

import spacy
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

VALID_ENVS: set[str] = {"dev", "prod"}


class AppConfig(BaseModel):
    """Application metadata and logging settings."""

    name: str = Field("Essay Grader", description="Application name.")
    version: str = Field("1.0", description="Application version.")
    debug: bool = Field(default=False, description="Whether debug mode is enabled.")
    log_level: str = Field("INFO", description="Application logging level.")


class SemanticConfig(BaseModel):
    """Configuration for semantic similarity calculations."""

    model_name: str = Field("all-MiniLM-L6-v2", description="SentenceTransformer model name or path.")
    chunk_size: int = Field(384, description="Target character size for semantic chunks.")
    overlap: int = Field(64, description="Overlap between adjacent semantic chunks.")
    batch_size: int = Field(32, description="Batch size for semantic model inference.")
    device: Literal["cpu", "cuda", "mps"] = Field("cpu", description="Hardware device for semantic inference.")

    class Config:
        """Legacy env prefix declaration."""

        env_prefix = "SEMANTIC_"


class SpacyConfig(BaseModel):
    """Configuration for spaCy model loading."""

    model_name: str = Field("en_core_web_sm", description="spaCy model name or path.")
    batch_size: int = Field(32, description="spaCy pipeline batch size.")
    device: Literal["cpu", "cuda"] = Field("cpu", description="Preferred spaCy device.")

    class Config:
        """Legacy env prefix declaration."""

        env_prefix = "SPACY_"


class AMRConfig(BaseModel):
    """Configuration for AMR-based similarity scoring."""

    enabled: bool = Field(default=False, description="Enable AMR scoring.")
    model_path: str = Field(default="", description="Absolute path to the downloaded amrlib parser directory.")
    device: Literal["cpu", "cuda"] = Field(default="cpu", description="Device to run the AMR parser on.")


class Settings(BaseSettings):
    """Application settings loaded from files and environment variables."""

    env: str = "dev"
    app: AppConfig = AppConfig()
    semantic: SemanticConfig = SemanticConfig()
    spacy_config: SpacyConfig = SpacyConfig()
    amr: AMRConfig = AMRConfig()
    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    if spacy_config.device == "cuda":  # pragma: no cover
        spacy.prefer_gpu()  # type: ignore # noqa: PGH003

    @field_validator("env")
    @classmethod
    def check_env_is_valid(cls, value: str) -> str:
        """Validate the active environment name."""

        env_lower = value.lower()
        if env_lower not in VALID_ENVS:
            msg = f"Invalid environment '{value}'. Must be one of {VALID_ENVS}"
            raise ValueError(msg)
        return env_lower
