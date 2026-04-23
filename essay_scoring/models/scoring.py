"""Top-level scoring output models."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from essay_scoring.models.analysis import SinglePairAnalysisResult
from essay_scoring.models.keyword import KeywordMatcherScore
from essay_scoring.models.similarity import SimilarityMetrics


class AMRScores(BaseModel):
    """AMR graph comparison scores."""

    smatch_fscore: Optional[float] = Field(default=None, description="Smatch F-score.")
    smatch_precision: Optional[float] = Field(default=None, description="Smatch precision.")
    smatch_recall: Optional[float] = Field(default=None, description="Smatch recall.")
    concept_jaccard: Optional[float] = Field(default=None, description="Concept Jaccard similarity.")
    named_entity_jaccard: Optional[float] = Field(default=None, description="Named entity Jaccard similarity.")
    negation_jaccard: Optional[float] = Field(default=None, description="Negation agreement.")
    root_similarity: Optional[float] = Field(default=None, description="Root concept similarity.")


class EssayScores(BaseModel):
    """Top-level score payload for an essay/reference comparison."""

    semantic_score: Optional[float] = Field(default=0.0, description="Overall semantic similarity score.")
    similarity_metrics: SimilarityMetrics = Field(..., description="String and vector similarity metrics.")
    text_score: SinglePairAnalysisResult = Field(..., description="Detailed text analysis output.")
    keyword_matcher: KeywordMatcherScore = Field(..., description="Keyword matching metrics.")
    pos_score: Optional[float] = Field(default=0.0, description="POS-based similarity score.")
    amr_scores: Optional[AMRScores] = Field(default=None, description="AMR similarity metrics.")
