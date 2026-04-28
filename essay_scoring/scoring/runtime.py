"""Runtime dependency loading for essay scoring."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable


@dataclass(slots=True)
class ScoringRuntime:
    """Container for runtime-loaded scoring dependencies."""

    amr_calculator: Any
    keyword_matcher_class: type
    score_pos: Callable[[str, str], float]
    semantic_model: Any
    semantic_similarity_class: type
    settings: Any
    similarity_calculator_class: type
    similarity_config: Any
    spacy_model: Any
    single_pair_analysis_input_class: type
    run_single_pair_text_analysis: Callable[[Any], Any]


def _load_module(module_name: str) -> Any:
    """Import and return a module by name."""

    return import_module(module_name)


def load_scoring_runtime() -> ScoringRuntime:
    """Load the legacy scoring dependencies lazily."""

    keyword_matcher_module = _load_module("essay_scoring.features.keyword_matcher")
    keyword_similarity_module = _load_module("essay_scoring.classic_similarity")
    pos_score_module = _load_module("essay_scoring.features.pos_score")
    semantic_match_module = _load_module("essay_scoring.semantic")
    settings_module = _load_module("essay_scoring.bootstrap.runtime")
    text_features_module = _load_module("essay_scoring.text_analysis")
    models_module = _load_module("essay_scoring.models")

    return ScoringRuntime(
        amr_calculator=settings_module.amr_calculator,
        keyword_matcher_class=keyword_matcher_module.KeywordMatcher,
        score_pos=pos_score_module.score_pos,
        semantic_model=settings_module.semantic_model,
        semantic_similarity_class=semantic_match_module.SemanticCosineSimilarity,
        settings=settings_module.settings,
        similarity_calculator_class=keyword_similarity_module.SimilarityCalculator,
        similarity_config=settings_module.similarity_config,
        spacy_model=settings_module.spacy_model,
        single_pair_analysis_input_class=models_module.SinglePairAnalysisInput,
        run_single_pair_text_analysis=text_features_module.run_single_pair_text_analysis,
    )
