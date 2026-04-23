"""Analysis result data models."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class SinglePairAnalysisInput(BaseModel):
    """Input data for a single essay/reference analysis pair."""

    model_answer: str = Field(..., description="The model or reference text.")
    student_text: str = Field(..., description="The student text to compare.")
    plagiarism_k: int = Field(default=3, gt=0, description="K-gram size for plagiarism detection.")
    plagiarism_window_radius: int = Field(default=50, gt=0, description="Window radius for plagiarism detection.")


class GraphSimilarityOutput(BaseModel):
    """Graph-based similarity result."""

    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Graph similarity score.")
    subgraph_nodes: int = Field(default=0, ge=0, description="Number of nodes in the common subgraph.")
    subgraph_edges: int = Field(default=0, ge=0, description="Number of edges in the common subgraph.")
    subgraph_density: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Density of the common subgraph.",
    )
    message: Optional[str] = Field(default=None, description="Additional context about graph similarity.")


class PlagiarismScore(BaseModel):
    """Plagiarism overlap score."""

    overlap_percentage: float = Field(default=0.0, ge=0.0, le=1.0, description="Normalized plagiarism score.")


class OverlapCoefficient(BaseModel):
    """Overlap coefficient result."""

    coefficient: float = Field(default=0.0, ge=0.0, le=1.0, description="Overlap coefficient.")


class SorensenDiceCoefficient(BaseModel):
    """Sørensen-Dice coefficient result."""

    coefficient: float = Field(default=0.0, ge=0.0, le=1.0, description="Dice coefficient.")


class CharEqualityScore(BaseModel):
    """Character equality score."""

    score: float = Field(default=0.0, ge=0.0, description="Character equality score.")


class SemanticGraphSimilarity(BaseModel):
    """Similarity values derived from semantic graphs."""

    similarity: float = Field(default=0.0, ge=0.0, le=1.0, description="Overall graph similarity.")
    nodes_jaccard: float = Field(default=0.0, ge=0.0, le=1.0, description="Node-set Jaccard similarity.")
    edges_jaccard: float = Field(default=0.0, ge=0.0, le=1.0, description="Edge-set Jaccard similarity.")


class SinglePairAnalysisResult(BaseModel):
    """Aggregated analysis output for a single pair of texts."""

    graph_similarity: Optional[GraphSimilarityOutput] = Field(default=None, description="Graph similarity output.")
    plagiarism_score: Optional[PlagiarismScore] = Field(default=None, description="Plagiarism score.")
    overlap_coefficient: Optional[OverlapCoefficient] = Field(default=None, description="Overlap coefficient.")
    dice_coefficient: Optional[SorensenDiceCoefficient] = Field(default=None, description="Dice coefficient.")
    char_equality_score: Optional[CharEqualityScore] = Field(default=None, description="Character equality score.")
    semantic_graph_similarity: Optional[SemanticGraphSimilarity] = Field(
        default=None,
        description="Semantic graph similarity.",
    )
