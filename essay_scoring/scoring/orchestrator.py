"""Essay scoring orchestration."""

from __future__ import annotations

import logging

from essay_scoring.models import AMRScores, EssayScores, KeywordMatcherConfig, SimilarityMetrics, SinglePairAnalysisResult
from essay_scoring.scoring.runtime import ScoringRuntime, load_scoring_runtime


def score_essay(
    essay: str,
    reference: str,
    runtime: ScoringRuntime | None = None,
) -> EssayScores:
    """Score an essay against a reference text using the configured pipeline."""

    resolved_runtime = runtime or load_scoring_runtime()

    sentence_semantic_model = resolved_runtime.semantic_similarity_class(
        model=resolved_runtime.semantic_model,
        chunk_size=resolved_runtime.settings.semantic.chunk_size,
        overlap=resolved_runtime.settings.semantic.overlap,
        batch_size=resolved_runtime.settings.semantic.batch_size,
    )

    general_similarity_calculator = resolved_runtime.similarity_calculator_class(
        config=resolved_runtime.similarity_config,
    )

    semantic_similarity_result = sentence_semantic_model.calculate_similarity(
        essay,
        reference,
        metrics_to_calculate=["cosine"],
    )
    main_semantic_score: float | None = None
    if semantic_similarity_result and semantic_similarity_result.cosine is not None:
        main_semantic_score = semantic_similarity_result.cosine
    else:
        logging.warning("Semantic cosine similarity calculation failed for essay prefix '%s'.", essay[:50])

    text_features_input = resolved_runtime.single_pair_analysis_input_class(
        model_answer=reference,
        student_text=essay,
    )
    detailed_text_analysis_results: SinglePairAnalysisResult = resolved_runtime.run_single_pair_text_analysis(
        text_features_input,
        spacy_nlp_model=resolved_runtime.spacy_model,
    )

    keyword_matcher_config = KeywordMatcherConfig(use_pos_tagging=True)
    keyword_matcher_instance = resolved_runtime.keyword_matcher_class(config=keyword_matcher_config)
    keyword_matching_scores = keyword_matcher_instance.find_matches_and_score(
        paragraph_a=reference,
        paragraph_b=essay,
    )

    essay_pos_similarity_score = resolved_runtime.score_pos(model_text=reference, candidate_text=essay)

    all_similarity_metrics: SimilarityMetrics = general_similarity_calculator.calculate_single_pair(reference, essay)

    amr_scores: AMRScores | None = None
    if resolved_runtime.amr_calculator is not None:
        raw = resolved_runtime.amr_calculator.calculate_amr_features(reference, essay)
        amr_scores = AMRScores(
            smatch_fscore=raw.get("smatch_fscore"),
            smatch_precision=raw.get("smatch_precision"),
            smatch_recall=raw.get("smatch_recall"),
            concept_jaccard=raw.get("concept_jaccard"),
            named_entity_jaccard=raw.get("named_entity_jaccard"),
            negation_jaccard=raw.get("negation_jaccard"),
            root_similarity=raw.get("root_similarity"),
        )

    return EssayScores(
        semantic_score=main_semantic_score,
        similarity_metrics=all_similarity_metrics,
        text_score=detailed_text_analysis_results,
        keyword_matcher=keyword_matching_scores.keywords_matcher_result,
        pos_score=essay_pos_similarity_score,
        amr_scores=amr_scores,
    )
