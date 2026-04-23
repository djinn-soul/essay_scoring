"""Constants and result helpers for AMR similarity."""

from __future__ import annotations

from typing import Optional

MAX_TEXT_SAMPLE_LENGTH = 100
NEGATION_PLACEHOLDER = "HAS_NEGATION"

AMR_RESULT_KEYS = (
    "smatch_fscore",
    "smatch_precision",
    "smatch_recall",
    "concept_jaccard",
    "named_entity_jaccard",
    "negation_jaccard",
    "root_similarity",
    "frame_similarity",
    "srl_similarity",
    "reentrancy_similarity",
    "degree_similarity",
    "quantifier_similarity",
    "wlk_similarity",
)

AMRFeatureResults = dict[str, Optional[float]]


def build_empty_amr_results() -> AMRFeatureResults:
    """Create a result payload with all supported AMR metrics unset."""

    return {key: None for key in AMR_RESULT_KEYS}


__all__ = [
    "AMR_RESULT_KEYS",
    "AMRFeatureResults",
    "MAX_TEXT_SAMPLE_LENGTH",
    "NEGATION_PLACEHOLDER",
    "build_empty_amr_results",
]
