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


@dataclass(slots=True)
class PreparedReference:
    """Precomputed reference artifacts reused across repeated scoring calls."""

    reference_text: str
    reference_embedding: Any | None
    reference_preprocessed_tokens: tuple[str, ...]
    reference_sw_tokens: tuple[str, ...]
    reference_pos_combinations: tuple[tuple[str, ...], ...]
    reference_word_vectors: Any | None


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


def prepare_reference(reference: str, runtime: ScoringRuntime | None = None) -> PreparedReference:
    """Build and return reusable artifacts for repeated scoring against one reference."""

    resolved_runtime = runtime or load_scoring_runtime()
    reference_text = reference if isinstance(reference, str) else str(reference)

    keyword_matcher_config_module = _load_module("essay_scoring.models")
    keyword_matcher_config = keyword_matcher_config_module.KeywordMatcherConfig(use_pos_tagging=True)
    keyword_matcher = resolved_runtime.keyword_matcher_class(config=keyword_matcher_config)
    stop_words = frozenset(getattr(keyword_matcher, "stop_words", []))
    reference_preprocessed_tokens = tuple(keyword_matcher._preprocess_text(reference_text, stop_words))

    plagiarism_module = _load_module("essay_scoring.text_analysis.plagiarism")
    reference_sw_tokens = tuple(plagiarism_module.preprocess_sw(reference_text))

    pos_score_module = _load_module("essay_scoring.features.pos_score")
    raw_pos_combinations = pos_score_module.extract_pos_combinations(reference_text)
    reference_pos_combinations = tuple(tuple(combo) for combo in raw_pos_combinations)

    graph_module = _load_module("essay_scoring.text_analysis.graph")
    reference_word_vectors = graph_module.create_word_vectors([reference_text])

    semantic_engine = resolved_runtime.semantic_similarity_class(
        model=resolved_runtime.semantic_model,
        chunk_size=resolved_runtime.settings.semantic.chunk_size,
        overlap=resolved_runtime.settings.semantic.overlap,
        batch_size=resolved_runtime.settings.semantic.batch_size,
    )
    reference_embedding = semantic_engine._get_aggregated_embedding(reference_text)

    return PreparedReference(
        reference_text=reference_text,
        reference_embedding=reference_embedding,
        reference_preprocessed_tokens=reference_preprocessed_tokens,
        reference_sw_tokens=reference_sw_tokens,
        reference_pos_combinations=reference_pos_combinations,
        reference_word_vectors=reference_word_vectors,
    )
