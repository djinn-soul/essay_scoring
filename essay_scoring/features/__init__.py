"""Feature extraction exports."""

from essay_scoring.features.keyword_matcher import DEFAULT_ALLOWED_POS_TAGS, PUNCTUATION_TABLE, KeywordMatcher
from essay_scoring.features.pos_score import (
    DUPLET_LENGTH,
    SIMILARITY_THRESHOLD,
    TRIPLET_LENGTH,
    calculate_pos_overlap,
    extract_pos_combinations,
    match_duplet,
    match_triplet,
    pos_combinations,
    score_pos,
)

__all__ = [
    "DEFAULT_ALLOWED_POS_TAGS",
    "DUPLET_LENGTH",
    "KeywordMatcher",
    "PUNCTUATION_TABLE",
    "SIMILARITY_THRESHOLD",
    "TRIPLET_LENGTH",
    "calculate_pos_overlap",
    "extract_pos_combinations",
    "match_duplet",
    "match_triplet",
    "pos_combinations",
    "score_pos",
]
