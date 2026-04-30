"""Essay scoring orchestration."""

from __future__ import annotations

import logging

from essay_scoring.models import AMRScores, EssayScores, KeywordMatcherConfig, KeywordMatcherScore, MatcherScores, SimilarityMetrics, SinglePairAnalysisResult
from essay_scoring.text_analysis.plagiarism import preprocess_sw
from essay_scoring.scoring.runtime import PreparedReference, ScoringRuntime, load_scoring_runtime


def score_essay(
    essay: str,
    reference: str | PreparedReference,
    runtime: ScoringRuntime | None = None,
) -> EssayScores:
    """Score an essay against a reference text using the configured pipeline."""

    resolved_runtime = runtime or load_scoring_runtime()
    reference_text = reference.reference_text if isinstance(reference, PreparedReference) else reference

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
        reference_text,
        metrics_to_calculate=["cosine"],
        precomputed_emb2=reference.reference_embedding if isinstance(reference, PreparedReference) else None,
    )
    main_semantic_score: float | None = None
    if semantic_similarity_result and semantic_similarity_result.cosine is not None:
        main_semantic_score = semantic_similarity_result.cosine
    else:
        logging.warning("Semantic cosine similarity calculation failed for essay prefix '%s'.", essay[:50])

    text_features_input = resolved_runtime.single_pair_analysis_input_class(
        model_answer=reference_text,
        student_text=essay,
    )
    detailed_text_analysis_results: SinglePairAnalysisResult = resolved_runtime.run_single_pair_text_analysis(
        text_features_input,
        spacy_nlp_model=resolved_runtime.spacy_model,
        preprocessed_student_sw_tokens=tuple(preprocess_sw(essay)),
        preprocessed_model_sw_tokens=reference.reference_sw_tokens if isinstance(reference, PreparedReference) else None,
    )

    keyword_matcher_config = KeywordMatcherConfig(use_pos_tagging=True)
    keyword_matcher_instance = resolved_runtime.keyword_matcher_class(config=keyword_matcher_config)
    if isinstance(reference, PreparedReference):
        stop_words = frozenset(keyword_matcher_instance.stop_words)
        candidate_tokens = tuple(keyword_matcher_instance._preprocess_text(essay, stop_words))
        vocab_cosine = keyword_matcher_instance._calculate_vocab_cosine_from_tokens(reference.reference_preprocessed_tokens, candidate_tokens)
        keywords_a = keyword_matcher_instance._extract_keywords_from_tokens(reference.reference_preprocessed_tokens)
        coverage = {"matched_keywords": [], "matched_keyword_count": 0, "keyword_coverage_score": 0.0}
        if keywords_a:
            coverage = keyword_matcher_instance._calculate_keyword_coverage_components_from_tokens(keywords_a, candidate_tokens)
        keyword_matching_scores = MatcherScores(
            matched_keywords=coverage["matched_keywords"],
            keywords_matcher_result=KeywordMatcherScore(
                keywords_from_a_count=len(keywords_a),
                matched_keyword_count=coverage["matched_keyword_count"],
                keyword_coverage_score=min(coverage["keyword_coverage_score"], 1.0),
                vocabulary_cosine_similarity=min(vocab_cosine, 1.0),
                reference_keywords=sorted(keywords_a),
                matched_keywords=coverage["matched_keywords"],
            ),
        )
    else:
        keyword_matching_scores = keyword_matcher_instance.find_matches_and_score(
            paragraph_a=reference_text,
            paragraph_b=essay,
        )

    essay_pos_similarity_score = resolved_runtime.score_pos(
        model_text=reference_text,
        candidate_text=essay,
        precomputed_model_combinations=reference.reference_pos_combinations if isinstance(reference, PreparedReference) else None,
    )

    all_similarity_metrics: SimilarityMetrics = general_similarity_calculator.calculate_single_pair(reference_text, essay)

    amr_scores: AMRScores | None = None
    if resolved_runtime.amr_calculator is not None:
        raw = resolved_runtime.amr_calculator.calculate_amr_features(reference_text, essay)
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
