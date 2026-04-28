"""Tests for packaged text-analysis orchestration helpers."""

from __future__ import annotations

from types import SimpleNamespace

import networkx as nx

import essay_scoring.text_analysis as text_analysis
import essay_scoring.text_analysis.analysis as ta_analysis
import essay_scoring.text_analysis.example as ta_example
from essay_scoring.models import (
    CharEqualityScore,
    GraphSimilarityOutput,
    OverlapCoefficient,
    PlagiarismScore,
    SemanticGraphSimilarity,
    SinglePairAnalysisInput,
    SinglePairAnalysisResult,
    SorensenDiceCoefficient,
)
from essay_scoring.text_analysis.models import FullTextAnalysisInput, FullTextAnalysisResult, LexicalFeaturesAnalysis


def test_single_pair_analysis_paths(monkeypatch) -> None:
    """Single-pair analysis should cover graph reuse, local build, and fallback branches."""

    monkeypatch.setattr(ta_analysis, "compute_plagiarism_score_fast", lambda text1, text2, config: PlagiarismScore(overlap_percentage=0.25))
    monkeypatch.setattr(ta_analysis, "calculate_overlap_coefficient", lambda text1, text2: OverlapCoefficient(coefficient=0.5))
    monkeypatch.setattr(
        ta_analysis,
        "calculate_sorensen_dice_coefficient",
        lambda text1, text2: SorensenDiceCoefficient(coefficient=0.6),
    )
    monkeypatch.setattr(ta_analysis, "get_char_by_char_equality_optimized", lambda text1, text2: CharEqualityScore(score=1.0))
    monkeypatch.setattr(ta_analysis, "calculate_graph_similarity", lambda graph, text1, text2: GraphSimilarityOutput(similarity_score=0.9, subgraph_nodes=2, subgraph_edges=1))
    monkeypatch.setattr(ta_analysis, "create_semantic_graph_spacy", lambda text, model: nx.Graph([(0, 1)]))
    monkeypatch.setattr(
        ta_analysis,
        "calculate_semantic_graph_similarity_spacy",
        lambda graph1, graph2: SemanticGraphSimilarity(similarity=0.8, nodes_jaccard=0.7, edges_jaccard=0.9),
    )

    graph = nx.Graph()
    graph.add_edge("a", "b")
    result = ta_analysis.run_single_pair_text_analysis(
        SinglePairAnalysisInput(model_answer="reference", student_text="essay"),
        existing_graph=graph,
        spacy_nlp_model=object(),
    )
    assert result.graph_similarity is not None and result.graph_similarity.similarity_score == 0.9
    assert result.semantic_graph_similarity is not None and result.semantic_graph_similarity.similarity == 0.8

    monkeypatch.setattr(ta_analysis, "create_word_vectors", lambda texts: SimpleNamespace(word_matrix_csr_scipy="matrix", words_vocabulary=["a"]))
    monkeypatch.setattr(ta_analysis, "build_graph_efficiently", lambda vectors: graph)
    built_result = ta_analysis.run_single_pair_text_analysis(SinglePairAnalysisInput(model_answer="reference", student_text="essay"))
    assert built_result.graph_similarity is not None and built_result.graph_similarity.similarity_score == 0.9

    monkeypatch.setattr(ta_analysis, "create_word_vectors", lambda texts: SimpleNamespace(word_matrix_csr_scipy=None, words_vocabulary=[]))
    fallback_result = ta_analysis.run_single_pair_text_analysis(SinglePairAnalysisInput(model_answer="reference", student_text="essay"))
    assert fallback_result.graph_similarity is not None and fallback_result.graph_similarity.message == "Graph not available or empty for this pair."


def test_full_analysis_and_example(monkeypatch, capsys) -> None:
    """Full analysis and example runner should cover success and lexical-failure branches."""

    assert text_analysis.run_single_pair_text_analysis is ta_analysis.run_single_pair_text_analysis

    graph = nx.Graph()
    graph.add_edge("a", "b")
    monkeypatch.setattr(ta_analysis, "create_word_vectors", lambda texts: SimpleNamespace(word_matrix_csr_scipy="matrix", words_vocabulary=["a"]))
    monkeypatch.setattr(ta_analysis, "build_graph_efficiently", lambda vectors: graph)
    monkeypatch.setattr(ta_analysis, "extract_lexical_features", lambda **kwargs: LexicalFeaturesAnalysis(student_features=[]))
    monkeypatch.setattr(
        ta_analysis,
        "run_single_pair_text_analysis",
        lambda inputs, existing_graph=None: SinglePairAnalysisResult(
            graph_similarity=GraphSimilarityOutput(similarity_score=0.5, subgraph_nodes=2, subgraph_edges=1),
            plagiarism_score=PlagiarismScore(overlap_percentage=0.25),
            overlap_coefficient=OverlapCoefficient(coefficient=0.5),
            dice_coefficient=SorensenDiceCoefficient(coefficient=0.6),
            char_equality_score=CharEqualityScore(score=1.0),
        ),
    )

    full_result, corpus_graph = ta_analysis.run_full_text_analysis(
        FullTextAnalysisInput(model_answers=["m1", "m2"], student_texts=["s1", "s2"]),
    )
    assert isinstance(full_result, FullTextAnalysisResult)
    assert corpus_graph is graph
    assert full_result.corpus_graph_metrics is not None and full_result.corpus_graph_metrics.nodes == 2
    assert full_result.per_student_analysis[0]["graph_similarity_to_model_avg"] == 0.5
    assert full_result.per_student_analysis[0]["plagiarism_score_to_model_max"] == 0.25

    monkeypatch.setattr(ta_analysis, "build_graph_efficiently", lambda vectors: nx.Graph())
    empty_graph_result, empty_graph = ta_analysis.run_full_text_analysis(
        FullTextAnalysisInput(model_answers=["m1"], student_texts=["s1"]),
    )
    assert empty_graph is None
    assert empty_graph_result.corpus_graph_metrics is None

    monkeypatch.setattr(ta_analysis, "extract_lexical_features", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    failing_result, no_graph = ta_analysis.run_full_text_analysis(FullTextAnalysisInput(model_answers=["m1"], student_texts=["s1"]))
    assert failing_result.student_lexical_features is None

    monkeypatch.setattr(ta_example, "run_full_text_analysis", lambda inputs: (full_result, graph))
    monkeypatch.setattr(
        ta_example,
        "run_single_pair_text_analysis",
        lambda inputs, existing_graph=None: SinglePairAnalysisResult(graph_similarity=GraphSimilarityOutput(similarity_score=1.0)),
    )
    example_result = ta_example.run_text_analysis_example()
    assert example_result["full"] is full_result
    assert isinstance(example_result["single"], SinglePairAnalysisResult)
    assert "Text analysis example completed." in capsys.readouterr().out
