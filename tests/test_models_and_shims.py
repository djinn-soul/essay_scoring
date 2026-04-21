"""Tests for model package exports."""

from __future__ import annotations

from essay_scoring import models


def test_model_exports_are_available_from_package() -> None:
    """The package models module should expose the expected public classes."""

    assert models.EssayScores.__name__ == "EssayScores"
    assert models.SimilarityMetrics.__name__ == "SimilarityMetrics"
    assert models.KeywordMatcherConfig.__name__ == "KeywordMatcherConfig"
    assert models.SinglePairAnalysisInput.__name__ == "SinglePairAnalysisInput"


def test_model_instantiation_roundtrip() -> None:
    """Core models should instantiate with representative data."""

    essay = models.Essay(text="essay", reference="reference")
    similarity = models.SimilarityMetrics(ratio=0.5, tfidf_cosine_similarity=0.4)
    tfidf = models.TfidfConfig(ngram_range=(1, 2), min_df=2)
    similarity_config = models.SimilarityCalculatorConfig(tfidf_config=tfidf)
    analysis_input = models.SinglePairAnalysisInput(model_answer="reference", student_text="essay")
    graph = models.GraphSimilarityOutput(similarity_score=1.0, subgraph_nodes=2, subgraph_edges=1)
    plagiarism = models.PlagiarismScore(overlap_percentage=0.25)
    overlap = models.OverlapCoefficient(coefficient=0.5)
    dice = models.SorensenDiceCoefficient(coefficient=0.75)
    char_score = models.CharEqualityScore(score=1.5)
    semantic_graph = models.SemanticGraphSimilarity(similarity=0.8, nodes_jaccard=0.7, edges_jaccard=0.6)
    analysis = models.SinglePairAnalysisResult(
        graph_similarity=graph,
        plagiarism_score=plagiarism,
        overlap_coefficient=overlap,
        dice_coefficient=dice,
        char_equality_score=char_score,
        semantic_graph_similarity=semantic_graph,
    )
    keyword_config = models.KeywordMatcherConfig(use_pos_tagging=True, allowed_pos_tags={"NN"})
    keyword_score = models.KeywordMatcherScore(
        keywords_from_a_count=2,
        matched_keyword_count=1,
        keyword_coverage_score=0.5,
        vocabulary_cosine_similarity=0.25,
    )
    matcher_scores = models.MatcherScores(matched_keywords=["alpha"], keywords_matcher_result=keyword_score)
    amr_scores = models.AMRScores(root_similarity=1.0)
    essay_scores = models.EssayScores(
        semantic_score=0.9,
        similarity_metrics=similarity,
        text_score=analysis,
        keyword_matcher=keyword_score,
        pos_score=0.2,
        amr_scores=amr_scores,
    )

    assert essay.text == "essay"
    assert tfidf.ngram_range == (1, 2)
    assert similarity_config.tfidf_config is tfidf
    assert analysis_input.student_text == "essay"
    assert matcher_scores.matched_keywords == ["alpha"]
    assert keyword_config.use_pos_tagging is True
    assert essay_scores.amr_scores is amr_scores
