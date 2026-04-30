"""Orchestration helpers for text analysis."""

from __future__ import annotations

import logging
from typing import Any

import networkx as nx
import numpy as np

from essay_scoring.models import GraphSimilarityOutput, SinglePairAnalysisInput, SinglePairAnalysisResult
from essay_scoring.text_analysis.graph import build_graph_efficiently, calculate_graph_similarity, create_word_vectors
from essay_scoring.text_analysis.models import (
    FullTextAnalysisInput,
    FullTextAnalysisResult,
    GraphMetrics,
    SmithWatermanConfig,
)
from essay_scoring.text_analysis.plagiarism import (
    calculate_overlap_coefficient,
    calculate_sorensen_dice_coefficient,
    compute_plagiarism_score_from_tokens,
    compute_plagiarism_score_fast,
    get_char_by_char_equality_optimized,
)
from essay_scoring.text_analysis.semantics import (
    calculate_semantic_graph_similarity_spacy,
    create_semantic_graph_spacy,
    extract_lexical_features,
)

logger = logging.getLogger(__name__)


def run_single_pair_text_analysis(
    inputs: SinglePairAnalysisInput,
    existing_graph: nx.Graph | None = None,
    spacy_nlp_model: object | None = None,
    preprocessed_student_sw_tokens: tuple[str, ...] | None = None,
    preprocessed_model_sw_tokens: tuple[str, ...] | None = None,
) -> SinglePairAnalysisResult:
    """Run the active single-pair analysis path used by essay scoring."""

    logger.info(
        "Starting single pair analysis for student text (first 30 chars): '%s...' and model answer (first 30 chars): '%s...'",
        inputs.student_text[:30],
        inputs.model_answer[:30],
    )
    results = SinglePairAnalysisResult()
    graph_to_use = existing_graph
    if graph_to_use is None:
        pair_vectors = create_word_vectors([inputs.model_answer, inputs.student_text])
        if pair_vectors.word_matrix_csr_scipy is not None and pair_vectors.words_vocabulary:
            graph_to_use = build_graph_efficiently(pair_vectors)
        else:
            logger.warning("Could not build local graph for single pair analysis (word vector creation failed).")

    if graph_to_use and graph_to_use.number_of_nodes() > 0:
        results.graph_similarity = calculate_graph_similarity(graph_to_use, inputs.student_text, inputs.model_answer)
    else:
        results.graph_similarity = GraphSimilarityOutput(
            similarity_score=0.0,
            subgraph_nodes=0,
            subgraph_edges=0,
            message="Graph not available or empty for this pair.",
        )

    if spacy_nlp_model is not None:
        model_semantic_graph = create_semantic_graph_spacy(inputs.model_answer, spacy_nlp_model)
        student_semantic_graph = create_semantic_graph_spacy(inputs.student_text, spacy_nlp_model)
        results.semantic_graph_similarity = calculate_semantic_graph_similarity_spacy(
            model_semantic_graph,
            student_semantic_graph,
        )

    sw_config = SmithWatermanConfig(k=inputs.plagiarism_k, window_radius=inputs.plagiarism_window_radius)
    if preprocessed_student_sw_tokens is not None and preprocessed_model_sw_tokens is not None:
        results.plagiarism_score = compute_plagiarism_score_from_tokens(
            list(preprocessed_student_sw_tokens),
            list(preprocessed_model_sw_tokens),
            config=sw_config,
        )
    else:
        results.plagiarism_score = compute_plagiarism_score_fast(inputs.student_text, inputs.model_answer, config=sw_config)
    results.overlap_coefficient = calculate_overlap_coefficient(inputs.student_text, inputs.model_answer)
    results.dice_coefficient = calculate_sorensen_dice_coefficient(inputs.student_text, inputs.model_answer)
    results.char_equality_score = get_char_by_char_equality_optimized(inputs.student_text, inputs.model_answer)
    logger.info("Single pair analysis finished for student '%s...'.", inputs.student_text[:30])
    return results


def run_full_text_analysis(inputs: FullTextAnalysisInput) -> tuple[FullTextAnalysisResult, nx.Graph | None]:
    """Run the full corpus text-analysis pipeline."""

    results = FullTextAnalysisResult()
    corpus_graph: nx.Graph | None = None
    all_corpus_texts = inputs.model_answers + inputs.student_texts

    word_vectors = create_word_vectors(all_corpus_texts)
    if word_vectors.word_matrix_csr_scipy is not None and word_vectors.words_vocabulary:
        corpus_graph = build_graph_efficiently(word_vectors)
        if corpus_graph and corpus_graph.number_of_nodes() > 0:
            results.corpus_graph_metrics = GraphMetrics(
                nodes=corpus_graph.number_of_nodes(),
                edges=corpus_graph.number_of_edges(),
                density=nx.density(corpus_graph) if corpus_graph.number_of_nodes() > 1 else 0.0,
            )
        else:
            corpus_graph = None

    try:
        results.student_lexical_features = extract_lexical_features(
            model_answers=inputs.model_answers,
            student_answers=inputs.student_texts,
            linkage_method=inputs.lexical_linkage_method,
            distance_metric=inputs.lexical_distance_metric,
            cluster_dist_thresh=inputs.lexical_cluster_dist_thresh,
        )
    except Exception:
        logger.exception("Error extracting lexical features.")
        results.student_lexical_features = None

    per_student_results: list[dict[str, Any]] = []
    for student_index, student_text in enumerate(inputs.student_texts):
        graph_scores: list[float] = []
        plagiarism_scores: list[float] = []
        overlap_scores: list[float] = []
        dice_scores: list[float] = []
        char_scores: list[float] = []
        for model_answer in inputs.model_answers:
            pair_result = run_single_pair_text_analysis(
                SinglePairAnalysisInput(
                    model_answer=model_answer,
                    student_text=student_text,
                    plagiarism_k=inputs.plagiarism_k,
                    plagiarism_window_radius=inputs.plagiarism_window_radius,
                ),
                existing_graph=corpus_graph,
            )
            if pair_result.graph_similarity:
                graph_scores.append(pair_result.graph_similarity.similarity_score)
            if pair_result.plagiarism_score:
                plagiarism_scores.append(pair_result.plagiarism_score.overlap_percentage)
            if pair_result.overlap_coefficient:
                overlap_scores.append(pair_result.overlap_coefficient.coefficient)
            if pair_result.dice_coefficient:
                dice_scores.append(pair_result.dice_coefficient.coefficient)
            if pair_result.char_equality_score:
                char_scores.append(pair_result.char_equality_score.score)

        per_student_results.append(
            {
                "student_text_index": student_index,
                "graph_similarity_to_model_avg": np.mean(graph_scores).item() if graph_scores else None,
                "plagiarism_score_to_model_max": np.max(plagiarism_scores).item() if plagiarism_scores else None,
                "overlap_coefficient_to_model_avg": np.mean(overlap_scores).item() if overlap_scores else None,
                "dice_coefficient_to_model_avg": np.mean(dice_scores).item() if dice_scores else None,
                "char_equality_to_model_avg": np.mean(char_scores).item() if char_scores else None,
            },
        )

    results.per_student_analysis = per_student_results
    return results, corpus_graph


__all__ = ["run_full_text_analysis", "run_single_pair_text_analysis"]
