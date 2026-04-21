"""Tests for packaged text-analysis helpers."""

from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import essay_scoring.text_analysis as text_analysis
import essay_scoring.text_analysis.graph as ta_graph
import essay_scoring.text_analysis.plagiarism as ta_plagiarism
import essay_scoring.text_analysis.semantics as ta_semantics
from essay_scoring.models import SemanticGraphSimilarity
from essay_scoring.text_analysis.models import (
    FullTextAnalysisInput,
    FullTextAnalysisResult,
    GraphMetrics,
    LexicalClusterFeature,
    LexicalFeaturesAnalysis,
    SmithWatermanConfig,
    SmithWatermanParams,
    WordVectorCreationResult,
)


def test_text_analysis_exports_and_models() -> None:
    """Package exports should point at the packaged implementations."""

    assert text_analysis.simple_tokenize is ta_graph.simple_tokenize
    assert text_analysis.compute_plagiarism_score_fast is ta_plagiarism.compute_plagiarism_score_fast
    assert text_analysis.extract_lexical_features is ta_semantics.extract_lexical_features

    word_vectors = WordVectorCreationResult(word_matrix_csr_scipy=csr_matrix([[1.0]]), words_vocabulary=["alpha"])
    assert word_vectors.words_vocabulary == ["alpha"]
    assert GraphMetrics(nodes=1, edges=0, density=0.0).nodes == 1
    assert SmithWatermanConfig().k == 3
    assert SmithWatermanParams(t1=["a"], t2=["a"], sm={"a": {"a": 1.0}}, gap_penalty=-1.0, win1=(0, 1), win2=(0, 1))
    assert LexicalFeaturesAnalysis(student_features=[LexicalClusterFeature(coph_min=0.0, coph_mean=0.0, coph_max=0.0, cluster_label=1, cluster_size=1, is_outlier=1, silhouette=0.0)]).student_features[0].cluster_label == 1
    assert isinstance(FullTextAnalysisInput(model_answers=["a"], student_texts=["b"]), FullTextAnalysisInput)
    assert isinstance(FullTextAnalysisResult(), FullTextAnalysisResult)


def test_graph_helpers(monkeypatch) -> None:
    """Graph helpers should cover tokenization, vectorization, graph building, and similarity paths."""

    assert ta_graph.simple_tokenize("Hello, World!") == ["hello", "world"]
    assert ta_graph.simple_tokenize(7) == []

    empty_vectors = ta_graph.create_word_vectors(["", "   ", 7])  # type: ignore[list-item]
    assert empty_vectors == WordVectorCreationResult()

    class FakeVectorizer:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        @staticmethod
        def fit_transform(texts: list[str]) -> csr_matrix:
            return csr_matrix([[1.0, 0.0], [0.0, 1.0]])

        @staticmethod
        def get_feature_names_out() -> np.ndarray:
            return np.array(["alpha", "beta"])

    monkeypatch.setattr(ta_graph, "CountVectorizer", FakeVectorizer)
    vectors = ta_graph.create_word_vectors(["Alpha", "Beta"])
    assert vectors.words_vocabulary == ["alpha", "beta"]

    class FailingVectorizer(FakeVectorizer):
        @staticmethod
        def fit_transform(texts: list[str]) -> csr_matrix:
            raise RuntimeError("boom")

    monkeypatch.setattr(ta_graph, "CountVectorizer", FailingVectorizer)
    assert ta_graph.create_word_vectors(["Alpha"]) == WordVectorCreationResult()

    assert ta_graph.build_graph_efficiently(WordVectorCreationResult()) .number_of_nodes()== 0

    class MemoryMatrix:
        @property
        def T(self) -> object:
            class DenseFailure:
                @staticmethod
                def toarray() -> np.ndarray:
                    raise MemoryError()

            return DenseFailure()

    assert ta_graph.build_graph_efficiently(SimpleNamespace(word_matrix_csr_scipy=MemoryMatrix(), words_vocabulary=["alpha"])).number_of_nodes() == 0

    class EmptyMatrix:
        @property
        def T(self) -> object:
            class EmptyDenseMatrix:
                @staticmethod
                def toarray() -> np.ndarray:
                    return np.array([])

            return EmptyDenseMatrix()

    assert ta_graph.build_graph_efficiently(SimpleNamespace(word_matrix_csr_scipy=EmptyMatrix(), words_vocabulary=["alpha"])).number_of_nodes() == 0

    class GoodMatrix:
        @property
        def T(self) -> object:
            class DenseMatrix:
                @staticmethod
                def toarray() -> np.ndarray:
                    return np.array([[1.0, 0.0], [0.5, 1.0]])

            return DenseMatrix()

    monkeypatch.setattr(ta_graph, "cosine_similarity", lambda matrix: np.array([[1.0, 0.5], [0.5, 1.0]]))
    graph = ta_graph.build_graph_efficiently(SimpleNamespace(word_matrix_csr_scipy=GoodMatrix(), words_vocabulary=["alpha", "beta"]))
    assert graph.number_of_edges() == 1

    assert ta_graph.calculate_graph_similarity(graph, "cat", "dog").message == "No common words in graph."

    sparse_graph = nx.Graph()
    sparse_graph.add_node("alpha")
    single_node_result = ta_graph.calculate_graph_similarity(sparse_graph, "alpha", "alpha")
    assert single_node_result.similarity_score == 0.0
    assert "Subgraph has < 2 nodes" in (single_node_result.message or "")

    full_graph = nx.Graph()
    full_graph.add_edge("alpha", "beta")
    success_result = ta_graph.calculate_graph_similarity(full_graph, "alpha beta", "beta alpha")
    assert success_result.similarity_score == 1.0

    monkeypatch.setattr(ta_graph.nx, "density", lambda subgraph: float("nan"))
    nan_result = ta_graph.calculate_graph_similarity(full_graph, "alpha beta", "beta alpha")
    assert nan_result.subgraph_density == 0.0

    monkeypatch.setattr(ta_graph.nx, "density", lambda subgraph: (_ for _ in ()).throw(ZeroDivisionError()))
    zero_division_result = ta_graph.calculate_graph_similarity(full_graph, "alpha beta", "beta alpha")
    assert zero_division_result.subgraph_density == 0.0


def test_plagiarism_helpers() -> None:
    """Plagiarism helpers should cover preprocessing, indexing, scoring, and overlap metrics."""

    assert ta_plagiarism.preprocess_sw("Hello, world!") == ["hello", "world"]
    assert ta_plagiarism.preprocess_sw("Hello, world!", lowercase=False, remove_punct=False) == ["Hello,", "world!"]
    assert ta_plagiarism.preprocess_sw(7) == []  # type: ignore[arg-type]

    assert ta_plagiarism.build_ngram_index([], 3) == {}
    assert ta_plagiarism.build_ngram_index(["a", "b", "c"], 2) == {("a", "b"): [0], ("b", "c"): [1]}

    sw_params = SmithWatermanParams(t1=["a", "b"], t2=["a", "c"], sm={"a": {"a": 1.0, "c": 0.0}, "b": {"a": 0.0, "c": 0.0}}, gap_penalty=-1.0, win1=(0, 2), win2=(0, 2))
    assert ta_plagiarism.smith_waterman_window(sw_params) == 1.0
    empty_params = SmithWatermanParams(t1=[], t2=["a"], sm={}, gap_penalty=-1.0, win1=(0, 0), win2=(0, 1))
    assert ta_plagiarism.smith_waterman_window(empty_params) == 0.0

    config = SmithWatermanConfig(k=2, window_radius=1, match_score=1.0)
    assert ta_plagiarism.compute_plagiarism_score_fast("", "abc", config).overlap_percentage == 0.0
    assert ta_plagiarism.compute_plagiarism_score_fast("alpha", "beta", SmithWatermanConfig(k=2, window_radius=1)).overlap_percentage == 0.0
    assert ta_plagiarism.compute_plagiarism_score_fast("alpha beta", "gamma delta", config).overlap_percentage == 0.0
    overlap = ta_plagiarism.compute_plagiarism_score_fast("alpha beta gamma", "zero alpha beta gamma", config)
    assert 0.0 <= overlap.overlap_percentage <= 1.0

    assert ta_plagiarism.calculate_overlap_coefficient("alpha beta", "beta gamma").coefficient == 0.5
    assert ta_plagiarism.calculate_sorensen_dice_coefficient("alpha beta", "beta gamma").coefficient == 0.5
    assert ta_plagiarism.get_char_by_char_equality_optimized(None, "abc").score == 0.0
    assert ta_plagiarism.get_char_by_char_equality_optimized("abc", "adc").score == 1.25


def test_semantic_and_lexical_helpers(monkeypatch) -> None:
    """Semantic graph and lexical feature helpers should cover success and fallback branches."""

    assert ta_semantics.create_semantic_graph_spacy("text", None) is None

    class FakeToken:
        def __init__(self, index: int, text: str, lemma: str, pos: str, children: list[object]) -> None:
            self.i = index
            self.text = text
            self.lemma_ = lemma
            self.pos_ = pos
            self.children = children

    class FakeChild:
        def __init__(self, index: int, dep: str) -> None:
            self.i = index
            self.dep_ = dep

    fake_doc = [FakeToken(0, "Alpha", "alpha", "NOUN", [FakeChild(1, "dep")]), FakeToken(1, "Beta", "beta", "NOUN", [])]
    graph = ta_semantics.create_semantic_graph_spacy("text", lambda text: fake_doc)
    assert graph is not None and graph.number_of_edges() == 1

    empty_similarity = ta_semantics.calculate_semantic_graph_similarity_spacy(None, graph)
    assert empty_similarity == SemanticGraphSimilarity(similarity=0.0, nodes_jaccard=0.0, edges_jaccard=0.0)

    graph2 = nx.Graph()
    graph2.add_edge(0, 1)
    sim = ta_semantics.calculate_semantic_graph_similarity_spacy(graph, graph2)
    assert sim.similarity == 1.0

    assert ta_semantics.preprocess_tfidf("Hello, World!") == "hello  world"
    assert ta_semantics.preprocess_tfidf(7) == ""  # type: ignore[arg-type]
    assert ta_semantics._build_error_lexical_features(["a"]).student_features[0].cluster_label == -1

    assert ta_semantics.extract_lexical_features([], ["a"]).student_features == []

    monkeypatch.setattr(ta_semantics, "preprocess_tfidf", lambda text: "")
    assert ta_semantics.extract_lexical_features(["a"], ["b"]).student_features == []

    monkeypatch.setattr(ta_semantics, "preprocess_tfidf", lambda text: text)

    class BadVectorizer:
        @staticmethod
        def fit_transform(texts: list[str]) -> object:
            raise ValueError("boom")

    monkeypatch.setattr(ta_semantics, "TfidfVectorizer", lambda: BadVectorizer())
    assert ta_semantics.extract_lexical_features(["a"], ["b"]).student_features == []

    class SmallVectorizer:
        @staticmethod
        def fit_transform(texts: list[str]) -> object:
            return SimpleNamespace(toarray=lambda: np.zeros((1, 0)))

    monkeypatch.setattr(ta_semantics, "TfidfVectorizer", lambda: SmallVectorizer())
    small_result = ta_semantics.extract_lexical_features(["a"], ["b"])
    assert small_result.student_features[0].cluster_label == -1

    class GoodVectorizer:
        @staticmethod
        def fit_transform(texts: list[str]) -> object:
            return SimpleNamespace(toarray=lambda: np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]))

    monkeypatch.setattr(ta_semantics, "TfidfVectorizer", lambda: GoodVectorizer())
    monkeypatch.setattr(ta_semantics, "pdist", lambda matrix, metric=None: np.array([1.0, 2.0, 3.0]))
    monkeypatch.setattr(ta_semantics, "linkage", lambda distances, method=None: (_ for _ in ()).throw(ValueError("boom")))
    linkage_error = ta_semantics.extract_lexical_features(["m1", "m2"], ["s1"])
    assert linkage_error.student_features[0].cluster_label == -1

    monkeypatch.setattr(ta_semantics, "linkage", lambda distances, method=None: np.array([[0.0, 1.0, 1.0, 2.0], [2.0, 3.0, 1.0, 3.0]]))
    monkeypatch.setattr(ta_semantics, "cophenet", lambda linkage_matrix, distances: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(ta_semantics, "squareform", lambda distances: np.zeros((3, 3)))
    monkeypatch.setattr(ta_semantics, "fcluster", lambda linkage_matrix, t=None, criterion=None: np.array([1, 1, 1]))
    fallback_result = ta_semantics.extract_lexical_features(["m1", "m2"], ["s1"])
    assert fallback_result.student_features[0].silhouette == 0.0

    monkeypatch.setattr(ta_semantics, "cophenet", lambda linkage_matrix, distances: (0.8, np.array([1.0, 2.0, 3.0])))
    monkeypatch.setattr(ta_semantics, "squareform", lambda distances: np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]))
    monkeypatch.setattr(ta_semantics, "fcluster", lambda linkage_matrix, t=None, criterion=None: np.array([1, 2, 2]))
    monkeypatch.setattr(ta_semantics, "silhouette_samples", lambda matrix, labels, metric=None: np.array([0.1, 0.2, 0.3]))
    success_result = ta_semantics.extract_lexical_features(["m1", "m2"], ["s1"])
    assert success_result.student_features[0].coph_mean == 2.5
    assert success_result.student_features[0].cluster_size == 2
