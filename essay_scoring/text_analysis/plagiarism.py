"""Plagiarism and overlap helpers for text analysis."""

from __future__ import annotations

import logging
import re
from collections import defaultdict

import numpy as np

from essay_scoring.models import CharEqualityScore, OverlapCoefficient, PlagiarismScore, SorensenDiceCoefficient
from essay_scoring.text_analysis.graph import simple_tokenize
from essay_scoring.text_analysis.models import SmithWatermanConfig, SmithWatermanParams

logger = logging.getLogger(__name__)


def preprocess_sw(text: str, *, lowercase: bool = True, remove_punct: bool = True) -> list[str]:
    """Preprocess text for plagiarism alignment."""

    if not isinstance(text, str):
        logger.warning("preprocess_sw received non-string input: %s. Returning empty list.", type(text))
        return []
    processed_text = text.lower() if lowercase else text
    processed_text = re.sub(r"[^\w\s]", " ", processed_text) if remove_punct else processed_text
    return [token for token in processed_text.split() if token]


def build_ngram_index(tokens: list[str], k: int) -> dict[tuple[str, ...], list[int]]:
    """Map k-grams to their starting indices."""

    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    if k <= 0 or not tokens or len(tokens) < k:
        logger.debug("Invalid input for build_ngram_index (k=%s, len(words)=%s). Returning empty index.", k, len(tokens))
        return dict(index)
    for index_start in range(len(tokens) - k + 1):
        index[tuple(tokens[index_start : index_start + k])].append(index_start)
    return dict(index)


def smith_waterman_window(params: SmithWatermanParams) -> float:
    """Run Smith-Waterman on the provided token windows."""

    tokens_a = params.t1[params.win1[0] : params.win1[1]]
    tokens_b = params.t2[params.win2[0] : params.win2[1]]
    if not tokens_a or not tokens_b:
        return 0.0

    h_matrix = np.zeros((len(tokens_a) + 1, len(tokens_b) + 1), dtype=float)
    max_score = 0.0
    for index_a in range(1, len(tokens_a) + 1):
        for index_b in range(1, len(tokens_b) + 1):
            match_value = params.sm.get(tokens_a[index_a - 1], {}).get(tokens_b[index_b - 1], params.mismatch_score)
            h_matrix[index_a, index_b] = max(
                0,
                h_matrix[index_a - 1, index_b - 1] + match_value,
                h_matrix[index_a - 1, index_b] + params.gap_penalty,
                h_matrix[index_a, index_b - 1] + params.gap_penalty,
            )
            max_score = max(max_score, h_matrix[index_a, index_b])
    return max_score


def compute_plagiarism_score_fast(text1: str, text2: str, config: SmithWatermanConfig) -> PlagiarismScore:
    """Compute plagiarism overlap using indexed Smith-Waterman windows."""

    tokens_a = preprocess_sw(text1)
    tokens_b = preprocess_sw(text2)
    return compute_plagiarism_score_from_tokens(tokens_a, tokens_b, config)


def compute_plagiarism_score_from_tokens(tokens_a: list[str], tokens_b: list[str], config: SmithWatermanConfig) -> PlagiarismScore:
    """Compute plagiarism overlap from preprocessed token lists."""

    if not tokens_a or not tokens_b:
        return PlagiarismScore(overlap_percentage=0.0)

    unique_words = set(tokens_a) | set(tokens_b)
    scoring_matrix = {word_a: {word_b: (config.match_score if word_a == word_b else config.mismatch_score) for word_b in unique_words} for word_a in unique_words}
    token_index = build_ngram_index(tokens_b, config.k)
    if not token_index:
        return PlagiarismScore(overlap_percentage=0.0)

    max_score = 0.0
    for index_a in range(len(tokens_a) - config.k + 1):
        current_kgram = tuple(tokens_a[index_a : index_a + config.k])
        if current_kgram not in token_index:
            continue
        for index_b in token_index[current_kgram]:
            params = SmithWatermanParams(
                t1=tokens_a,
                t2=tokens_b,
                sm=scoring_matrix,
                gap_penalty=config.gap_penalty,
                win1=(max(0, index_a - config.window_radius), min(len(tokens_a), index_a + config.k + config.window_radius)),
                win2=(max(0, index_b - config.window_radius), min(len(tokens_b), index_b + config.k + config.window_radius)),
                mismatch_score=config.mismatch_score,
            )
            max_score = max(max_score, smith_waterman_window(params))

    denominator = min(len(tokens_a), len(tokens_b)) * config.match_score
    normalized = 0.0 if denominator == 0 else max_score / denominator
    return PlagiarismScore(overlap_percentage=min(max(normalized, 0.0), 1.0))


def calculate_overlap_coefficient(text1: str, text2: str) -> OverlapCoefficient:
    """Calculate the overlap coefficient for two token sets."""

    set_a = set(simple_tokenize(text1))
    set_b = set(simple_tokenize(text2))
    min_set_len = min(len(set_a), len(set_b))
    return OverlapCoefficient(coefficient=(len(set_a.intersection(set_b)) / min_set_len) if min_set_len > 0 else 0.0)


def calculate_sorensen_dice_coefficient(text1: str, text2: str) -> SorensenDiceCoefficient:
    """Calculate the Sørensen-Dice coefficient for two token sets."""

    set_a = set(simple_tokenize(text1))
    set_b = set(simple_tokenize(text2))
    denominator = len(set_a) + len(set_b)
    return SorensenDiceCoefficient(coefficient=(2 * len(set_a.intersection(set_b)) / denominator) if denominator > 0 else 0.0)


def get_char_by_char_equality_optimized(text1: str | None, text2: str | None) -> CharEqualityScore:
    """Calculate a geometrically decaying character-equality score."""

    if text1 is None or text2 is None:
        logger.debug("One or both input strings are None for char_by_char_equality. Score is 0.")
        return CharEqualityScore(score=0.0)

    total_score = 0.0
    weight = 1.0
    for char_a, char_b in zip(str(text1), str(text2)):
        if char_a == char_b:
            total_score += weight
        weight *= 0.5
    return CharEqualityScore(score=total_score)


__all__ = [
    "build_ngram_index",
    "calculate_overlap_coefficient",
    "calculate_sorensen_dice_coefficient",
    "compute_plagiarism_score_fast",
    "compute_plagiarism_score_from_tokens",
    "get_char_by_char_equality_optimized",
    "preprocess_sw",
    "smith_waterman_window",
]
