"""Local models for text-analysis helpers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from scipy.sparse import csr_matrix as ScipyCSRMatrix


class WordVectorCreationResult(BaseModel):
    """Sparse word-vector output from CountVectorizer."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    word_matrix_csr_scipy: ScipyCSRMatrix | None = Field(default=None)
    words_vocabulary: list[str] = Field(default_factory=list)


class GraphMetrics(BaseModel):
    """Basic graph metrics summary."""

    nodes: int = Field(..., ge=0)
    edges: int = Field(..., ge=0)
    density: float | None = Field(default=None, ge=0.0, le=1.0)


class SmithWatermanParams(BaseModel):
    """Parameters for a windowed Smith-Waterman run."""

    t1: list[str]
    t2: list[str]
    sm: dict[str, dict[str, float]]
    gap_penalty: float
    win1: tuple[int, int]
    win2: tuple[int, int]
    mismatch_score: float = -1.0


class LexicalClusterFeature(BaseModel):
    """Clustering-derived lexical features for one student text."""

    coph_min: float
    coph_mean: float
    coph_max: float
    cluster_label: int
    cluster_size: int
    is_outlier: int = Field(..., ge=0, le=1)
    silhouette: float


class LexicalFeaturesAnalysis(BaseModel):
    """Container for per-student lexical features."""

    student_features: list[LexicalClusterFeature] = Field(default_factory=list)


class SmithWatermanConfig(BaseModel):
    """Configuration for plagiarism alignment."""

    k: int = Field(default=3, gt=0)
    window_radius: int = Field(default=50, gt=0)
    match_score: float = 1.0
    mismatch_score: float = 0.0
    gap_penalty: float = -1.0


class FullTextAnalysisInput(BaseModel):
    """Inputs for full text-analysis runs."""

    model_answers: list[str]
    student_texts: list[str]
    plagiarism_k: int = Field(default=3, gt=0)
    plagiarism_window_radius: int = Field(default=50, gt=0)
    lexical_linkage_method: str = "average"
    lexical_distance_metric: str = "sqeuclidean"
    lexical_cluster_dist_thresh: float = Field(default=0.5, gt=0)


class FullTextAnalysisResult(BaseModel):
    """Outputs for full text-analysis runs."""

    corpus_graph_metrics: GraphMetrics | None = None
    student_lexical_features: LexicalFeaturesAnalysis | None = None
    per_student_analysis: list[dict[str, Any]] = Field(default_factory=list)


__all__ = [
    "FullTextAnalysisInput",
    "FullTextAnalysisResult",
    "GraphMetrics",
    "LexicalClusterFeature",
    "LexicalFeaturesAnalysis",
    "SmithWatermanConfig",
    "SmithWatermanParams",
    "WordVectorCreationResult",
]
