"""Semantic similarity exports."""

from essay_scoring.semantic.calculator import SemanticCosineSimilarity, SentenceTransformer, torch
from essay_scoring.semantic.constants import (
    ALLOWED_METRICS_MAP,
    ALL_METRIC_KEYS,
    BAD_SIMILARITY_SCORE,
    DEFAULT_DISTANCE_THRESHOLD,
    GOOD_SIMILARITY_SCORE,
    METRIC_COSINE,
    METRIC_EUCLIDEAN,
    METRIC_MANHATTAN,
)
from essay_scoring.semantic.example import run_semantic_similarity_example
from essay_scoring.semantic.models import SimilarityScores

__all__ = [
    "ALLOWED_METRICS_MAP",
    "ALL_METRIC_KEYS",
    "BAD_SIMILARITY_SCORE",
    "DEFAULT_DISTANCE_THRESHOLD",
    "GOOD_SIMILARITY_SCORE",
    "METRIC_COSINE",
    "METRIC_EUCLIDEAN",
    "METRIC_MANHATTAN",
    "SemanticCosineSimilarity",
    "SentenceTransformer",
    "SimilarityScores",
    "run_semantic_similarity_example",
    "torch",
]
