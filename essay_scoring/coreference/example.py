"""Standalone examples for coreference resolution."""

from __future__ import annotations

from essay_scoring.coreference.resolver import rule_based_coref_resolution_v4

SAMPLE_TEXTS = {
    "Pleonastic It": "It is raining heavily today. It seems that the game will be cancelled.",
    "Relative Who": "The man who arrived late missed the announcement.",
    "Proper Noun Partial": "Chairman John Smith entered. Smith looked tired.",
}


def run_coreference_example() -> dict[str, list[tuple[dict[str, object], dict[str, object], float, str]]]:
    """Run a compact set of sample texts through the rule-based resolver."""

    results = {label: rule_based_coref_resolution_v4(text, search_sentences=2, use_similarity_fallback=False) for label, text in SAMPLE_TEXTS.items()}
    print("Coreference example completed.")
    return results


__all__ = ["SAMPLE_TEXTS", "run_coreference_example"]
