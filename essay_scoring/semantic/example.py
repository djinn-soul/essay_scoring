"""Standalone semantic similarity example runner."""

from __future__ import annotations

import logging
import os
from typing import Callable

from essay_scoring.semantic.calculator import SemanticCosineSimilarity, SentenceTransformer, torch
from essay_scoring.semantic.constants import (
    ALLOWED_METRICS_MAP,
    BAD_SIMILARITY_SCORE,
    DEFAULT_DISTANCE_THRESHOLD,
    GOOD_SIMILARITY_SCORE,
    METRIC_COSINE,
)
from essay_scoring.semantic.models import SimilarityScores

logger = logging.getLogger(__name__)


def _configure_example_logging() -> tuple[object | None, Callable[[], None]]:
    """Configure logging for the example runner."""

    logging.root.handlers.clear()
    log_level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    logging.root.setLevel(log_level)

    try:
        from rich.console import Console
        from rich.logging import RichHandler
    except ImportError:
        logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        return None, lambda: print("-" * 60)

    console = Console()
    rich_handler = RichHandler(
        level=log_level,
        show_path=False,
        rich_tracebacks=True,
        markup=True,
        console=Console(stderr=True),
    )
    logging.root.addHandler(rich_handler)
    return console, lambda: console.print("-" * 60, style="dim")


def _select_device() -> str:
    """Choose the best available inference device."""

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _format_scores(scores: SimilarityScores) -> str:
    """Format score objects for logs."""

    calculated_scores = scores.model_dump(by_alias=True, exclude_none=True)
    if not calculated_scores:
        return "No metrics calculated or returned an empty set."

    output_parts: list[str] = []
    for metric_key, value in calculated_scores.items():
        color = "default"
        if metric_key == METRIC_COSINE:
            color = "green" if value > GOOD_SIMILARITY_SCORE else "yellow" if value > BAD_SIMILARITY_SCORE else "red"
        elif value < DEFAULT_DISTANCE_THRESHOLD:
            color = "green"
        elif value < 1.0:
            color = "yellow"
        else:
            color = "red"
        output_parts.append(f"{metric_key}=[{color}]{value:.4f}[/{color}]")
    return " | ".join(output_parts)


def run_semantic_similarity_example() -> list[tuple[str, SimilarityScores | None]]:
    """Run the standalone semantic similarity example suite."""

    print("Running Semantic Similarity Example...")
    console, separator = _configure_example_logging()
    logger.info(
        "Starting Semantic Similarity Example%s",
        " [bold green](using Rich logging)[/bold green]" if console else " (using standard logging)",
    )

    model_name = os.environ.get("MODEL_NAME", "all-MiniLM-L6-v2")
    model = SentenceTransformer(model_name, device=_select_device())
    semantic_calculator = SemanticCosineSimilarity(
        model=model,
        chunk_size=int(os.environ.get("CHUNK_SIZE", "384")),
        overlap=int(os.environ.get("OVERLAP", "64")),
        batch_size=int(os.environ.get("BATCH_SIZE", "32")),
    )

    text_a = "The quick brown fox jumps over the lazy dog."
    text_b = "A fast, dark-colored fox leaps above a sleepy canine."
    text_c = "The weather is pleasant today, ideal for outdoor activities."
    text_empty = ""
    text_whitespace = "   "
    test_cases = [
        ("Similar Texts (Default - Cosine only)", text_a, text_b, None),
        ("Similar Texts (All Metrics)", text_a, text_b, list(ALLOWED_METRICS_MAP)),
        ("Dissimilar Texts (All Metrics)", text_a, text_c, list(ALLOWED_METRICS_MAP)),
        ("Identical Texts (All Metrics)", text_a, text_a, list(ALLOWED_METRICS_MAP)),
        ("One Empty (Default - Cosine)", text_a, text_empty, None),
        ("Empty vs Whitespace (All)", text_empty, text_whitespace, list(ALLOWED_METRICS_MAP)),
        ("Invalid Metric Requested", text_a, text_b, [METRIC_COSINE, "nonexistent_metric"]),
        ("Empty Metrics List (No calculation)", text_a, text_b, []),
    ]

    results: list[tuple[str, SimilarityScores | None]] = []
    for description, text1, text2, metrics in test_cases:
        scores = semantic_calculator.calculate_similarity(text1, text2, metrics_to_calculate=metrics)
        results.append((description, scores))
        if scores is None:
            logger.warning("Result - %s: Calculation failed or returned None", description)
        else:
            logger.info("Result - %s: %s", description, _format_scores(scores))
        separator()

    logger.info("Semantic Similarity Example finished.")
    return results


__all__ = ["run_semantic_similarity_example"]
