"""Compatibility wrapper for packaged AMR utilities."""

from essay_scoring.amr import (
    AMRSimilarityCalculator,
    AMR_RESULT_KEYS,
    EXAMPLE_TEXT_PAIRS,
    MAX_TEXT_SAMPLE_LENGTH,
    NEGATION_PLACEHOLDER,
    build_empty_amr_results,
    get_graph_concepts,
    get_named_entities,
    get_negations,
    get_root_concept,
    parse_amr,
    run_amr_similarity_example,
)

__all__ = [
    "AMRSimilarityCalculator",
    "AMR_RESULT_KEYS",
    "EXAMPLE_TEXT_PAIRS",
    "MAX_TEXT_SAMPLE_LENGTH",
    "NEGATION_PLACEHOLDER",
    "build_empty_amr_results",
    "get_graph_concepts",
    "get_named_entities",
    "get_negations",
    "get_root_concept",
    "parse_amr",
    "run_amr_similarity_example",
]

if __name__ == "__main__":  # pragma: no cover
    run_amr_similarity_example()
