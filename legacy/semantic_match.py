"""Compatibility wrapper for packaged semantic similarity utilities."""

from essay_scoring.semantic import (
    ALLOWED_METRICS_MAP,
    ALL_METRIC_KEYS,
    BAD_SIMILARITY_SCORE,
    DEFAULT_DISTANCE_THRESHOLD,
    GOOD_SIMILARITY_SCORE,
    METRIC_COSINE,
    METRIC_EUCLIDEAN,
    METRIC_MANHATTAN,
    SemanticCosineSimilarity,
    SentenceTransformer,
    SimilarityScores,
    run_semantic_similarity_example,
    torch,
)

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

if __name__ == "__main__":  # pragma: no cover
    run_semantic_similarity_example()
