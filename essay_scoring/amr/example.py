"""Standalone AMR similarity example."""

from __future__ import annotations

from essay_scoring.amr.calculator import AMRSimilarityCalculator

EXAMPLE_TEXT_PAIRS = [
    ("Similar Paragraphs (A vs B)", "The boy wants to visit the park. He likes green trees.", "The child desires to go to the green park. He loves trees."),
    ("Dissimilar Paragraphs (A vs C)", "The boy wants to visit the park. He likes green trees.", "A girl eats an apple quickly. She finished her snack."),
    ("Paragraph A vs Empty", "The boy wants to visit the park. He likes green trees.", ""),
]


def _resolve_amr_calculator(default: AMRSimilarityCalculator | None = None) -> AMRSimilarityCalculator | None:
    """Resolve the calculator to use for the example run."""

    if default is not None:
        return default
    from essay_scoring.bootstrap import runtime as bootstrap_runtime

    return bootstrap_runtime.amr_calculator


def run_amr_similarity_example(calculator: AMRSimilarityCalculator | None = None) -> list[dict[str, object]]:
    """Run a small AMR example set and return the results."""

    resolved_calculator = _resolve_amr_calculator(calculator)
    if resolved_calculator is None:
        print("AMR similarity example skipped: calculator unavailable.")
        return []

    results: list[dict[str, object]] = []
    for description, text1, text2 in EXAMPLE_TEXT_PAIRS:
        results.append(
            {
                "description": description,
                "text1": text1,
                "text2": text2,
                "scores": resolved_calculator.calculate_amr_features(text1, text2),
            },
        )
    print("AMR similarity example completed.")
    return results


__all__ = ["EXAMPLE_TEXT_PAIRS", "run_amr_similarity_example"]
