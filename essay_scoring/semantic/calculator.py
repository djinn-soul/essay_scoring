"""SentenceTransformer-backed semantic similarity utilities."""

from __future__ import annotations

import logging

from essay_scoring.semantic.constants import (
    ALLOWED_METRICS_MAP,
    METRIC_COSINE,
    METRIC_EUCLIDEAN,
    METRIC_MANHATTAN,
)
from essay_scoring.semantic.models import SimilarityScores

try:
    import torch
    import torch.nn.functional as F  # noqa: N812
    from sentence_transformers import SentenceTransformer
except ImportError as error:  # pragma: no cover - depends on image dependencies
    missing_lib = "torch" if "torch" in str(error).lower() else "sentence-transformers"
    raise ImportError(f"Missing {missing_lib}. Original error: {error}") from error


logger = logging.getLogger(__name__)


def _resolve_model_name(model: SentenceTransformer) -> str:
    """Return the best available model name for logging."""

    config_name = getattr(getattr(model, "config", {}), "name", None)
    if config_name:
        return config_name

    st_config_name = getattr(model, "_model_config", {}).get("name")
    if st_config_name:
        return st_config_name

    if hasattr(model, "name_or_path"):
        return str(model.name_or_path)
    return model.__class__.__name__


class SemanticCosineSimilarity:
    """Compute semantic similarity and distance metrics for two texts."""

    def __init__(
        self,
        model: SentenceTransformer,
        chunk_size: int = 384,
        overlap: int = 64,
        batch_size: int = 32,
    ) -> None:
        if not isinstance(model, SentenceTransformer):
            raise TypeError("Model must be an instance of sentence_transformers.SentenceTransformer.")
        if not all(isinstance(value, int) for value in [chunk_size, overlap, batch_size]):
            raise TypeError("chunk_size, overlap, and batch_size must all be integers.")
        if overlap < 0:
            raise ValueError("Overlap (overlap) cannot be negative.")
        if chunk_size <= overlap:
            raise ValueError(f"chunk_size ({chunk_size}) must be strictly greater than overlap ({overlap}).")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.model = model
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.batch_size = batch_size
        logger.info(
            "SemanticCosineSimilarity initialized with model=%s chunk_size=%s overlap=%s batch_size=%s",
            _resolve_model_name(model),
            chunk_size,
            overlap,
            batch_size,
        )

    def _get_aggregated_embedding(self, text: str) -> torch.Tensor | None:
        """Return a single embedding for a text, using chunk aggregation when needed."""

        if not isinstance(text, str) or not text.strip():
            logger.warning("Input text is empty, whitespace-only, or not a string.")
            return None

        text_stripped = text.strip()
        try:
            if len(text_stripped) <= self.chunk_size:
                embedding = self.model.encode(text_stripped, convert_to_tensor=True, show_progress_bar=False)
                aggregated_embedding = embedding.squeeze()
            else:
                step = self.chunk_size - self.overlap
                valid_chunks = [
                    text_stripped[index : index + self.chunk_size]
                    for index in range(0, len(text_stripped), step)
                    if text_stripped[index : index + self.chunk_size].strip()
                ]
                chunk_embeddings = self.model.encode(
                    valid_chunks,
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    show_progress_bar=len(valid_chunks) > self.batch_size,
                )
                if chunk_embeddings.nelement() == 0:
                    logger.error("SentenceTransformer returned an empty tensor while encoding chunks.")
                    return None
                aggregated_embedding = torch.mean(chunk_embeddings, dim=0)
        except Exception:
            logger.exception("Failed to encode or aggregate text '%s...'", text_stripped[:70])
            return None

        if aggregated_embedding.dim() == 0:
            return aggregated_embedding.unsqueeze(0)
        return aggregated_embedding

    def _resolve_requested_metrics(self, metrics_to_calculate: list[str] | None) -> set[str]:
        """Translate requested metric names into internal metric keys."""

        if metrics_to_calculate is None:
            return {METRIC_COSINE}

        requested_metrics: set[str] = set()
        for metric_name in metrics_to_calculate:
            metric_key = ALLOWED_METRICS_MAP.get(metric_name.lower())
            if metric_key:
                requested_metrics.add(metric_key)
            else:
                logger.warning("Unknown metric '%s' requested. Allowed metrics: %s", metric_name, list(ALLOWED_METRICS_MAP))
        return requested_metrics

    def _handle_early_exit_cases(
        self,
        text1: str,
        text2: str,
        *,
        is_text1_empty: bool,
        is_text2_empty: bool,
        requested_metrics: set[str],
    ) -> tuple[bool, SimilarityScores | None]:
        """Return precomputed results for trivial similarity cases."""

        if text1 == text2 or (is_text1_empty and is_text2_empty):
            scores_data: dict[str, float] = {}
            if METRIC_COSINE in requested_metrics:
                scores_data[METRIC_COSINE] = 1.0
            if METRIC_EUCLIDEAN in requested_metrics:
                scores_data[METRIC_EUCLIDEAN] = 0.0
            if METRIC_MANHATTAN in requested_metrics:
                scores_data[METRIC_MANHATTAN] = 0.0
            return False, SimilarityScores(**scores_data)

        if is_text1_empty != is_text2_empty:
            logger.warning("One input text is empty while the other is not.")
            return False, None

        if not requested_metrics:
            return False, SimilarityScores()

        return True, None

    def _calculate_metrics_for_embeddings(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        requested_metrics: set[str],
    ) -> SimilarityScores:
        """Calculate the requested metrics from two 1D embeddings."""

        emb1_reshaped = emb1.unsqueeze(0)
        emb2_reshaped = emb2.unsqueeze(0)
        scores_data: dict[str, float] = {}

        if METRIC_COSINE in requested_metrics:
            cosine_tensor = F.cosine_similarity(emb1_reshaped, emb2_reshaped)
            scores_data[METRIC_COSINE] = max(-1.0, min(1.0, cosine_tensor.item()))
        if METRIC_EUCLIDEAN in requested_metrics:
            scores_data[METRIC_EUCLIDEAN] = torch.cdist(emb1_reshaped, emb2_reshaped, p=2.0).item()
        if METRIC_MANHATTAN in requested_metrics:
            scores_data[METRIC_MANHATTAN] = torch.cdist(emb1_reshaped, emb2_reshaped, p=1.0).item()

        return SimilarityScores(**scores_data)

    def calculate_similarity(
        self,
        text1: str,
        text2: str,
        metrics_to_calculate: list[str] | None = None,
        *,
        precomputed_emb2: torch.Tensor | None = None,
    ) -> SimilarityScores | None:
        """Calculate the requested semantic metrics for two texts."""

        requested_metrics = self._resolve_requested_metrics(metrics_to_calculate)
        proceed, early_result = self._handle_early_exit_cases(
            text1,
            text2,
            is_text1_empty=not isinstance(text1, str) or not text1.strip(),
            is_text2_empty=not isinstance(text2, str) or not text2.strip(),
            requested_metrics=requested_metrics,
        )
        if not proceed:
            return early_result

        try:
            emb1 = self._get_aggregated_embedding(text1)
            emb2 = precomputed_emb2 if precomputed_emb2 is not None else self._get_aggregated_embedding(text2)
            if emb1 is None or emb2 is None:
                logger.error("Could not generate valid embeddings for one or both texts.")
                return None
            if emb1.dim() != 1 or emb2.dim() != 1:
                logger.error("Embeddings have unexpected dimensions: emb1=%s emb2=%s", emb1.shape, emb2.shape)
                return None
            return self._calculate_metrics_for_embeddings(emb1, emb2, requested_metrics)
        except Exception:
            logger.exception("An unexpected error occurred during semantic similarity calculation.")
            return None


__all__ = ["SemanticCosineSimilarity", "SentenceTransformer", "torch"]
