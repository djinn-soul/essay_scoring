"""Keyword matching data models."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class KeywordMatcherConfig(BaseModel):
    """Configuration for keyword matching."""

    use_lemmatization: bool = Field(default=True, description="Whether to lemmatize extracted keywords.")
    use_pos_tagging: bool = Field(default=False, description="Whether to use POS filtering for keywords.")
    allowed_pos_tags: Optional[set[str]] = Field(
        default=None,
        description="POS tags allowed during keyword extraction.",
    )
    custom_stop_words: Optional[set[str]] = Field(
        default=None,
        description="Custom stop words to add to the keyword matcher.",
    )

    model_config = ConfigDict(extra="forbid")


class KeywordMatcherScore(BaseModel):
    """Counts and scores produced by keyword matching."""

    keywords_from_a_count: int = Field(default=0, ge=0, description="Keywords extracted from the source text.")
    matched_keyword_count: int = Field(default=0, ge=0, description="Keywords found in the target text.")
    keyword_coverage_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Keyword coverage score.")
    vocabulary_cosine_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Cosine similarity between keyword vocabularies.",
    )
    reference_keywords: list[str] = Field(default_factory=list, description="All keywords extracted from the reference.")
    matched_keywords: list[str] = Field(default_factory=list, description="Keywords from reference found in the essay.")


class MatcherScores(BaseModel):
    """Detailed keyword matching result."""

    matched_keywords: list[str] = Field(default_factory=list, description="Matched keywords from the source text.")
    keywords_matcher_result: KeywordMatcherScore = Field(..., description="Aggregate keyword matching metrics.")

    model_config = ConfigDict(extra="forbid")
