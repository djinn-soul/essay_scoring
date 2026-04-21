"""Lexical and semantic graph helpers for text analysis."""

from __future__ import annotations

import logging
import re
from typing import Any

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_samples

from essay_scoring.models import SemanticGraphSimilarity
from essay_scoring.text_analysis.models import LexicalClusterFeature, LexicalFeaturesAnalysis

logger = logging.getLogger(__name__)


def create_semantic_graph_spacy(text: str, spacy_nlp_model: Any) -> nx.Graph | None:
    """Create a semantic dependency graph from spaCy output."""

    if spacy_nlp_model is None:
        logger.warning("spaCy model (spacy_nlp_model) not loaded. Cannot create semantic graph.")
        return None
    doc = spacy_nlp_model(text)
    graph = nx.Graph()
    for token in doc:
        graph.add_node(token.i, text=token.text, lemma=token.lemma_, pos=token.pos_)
        for child in token.children:
            graph.add_edge(token.i, child.i, label=child.dep_)
    return graph


def calculate_semantic_graph_similarity_spacy(graph1: nx.Graph | None, graph2: nx.Graph | None) -> SemanticGraphSimilarity:
    """Compute semantic graph similarity via node and edge Jaccard overlap."""

    if graph1 is None or graph2 is None or graph1.number_of_nodes() == 0 or graph2.number_of_nodes() == 0:
        return SemanticGraphSimilarity(similarity=0.0, nodes_jaccard=0.0, edges_jaccard=0.0)

    nodes1, nodes2 = set(graph1.nodes), set(graph2.nodes)
    edges1, edges2 = set(graph1.edges), set(graph2.edges)
    nodes_jaccard = len(nodes1.intersection(nodes2)) / len(nodes1.union(nodes2)) if nodes1.union(nodes2) else 0.0
    edges_jaccard = len(edges1.intersection(edges2)) / len(edges1.union(edges2)) if edges1.union(edges2) else 0.0
    return SemanticGraphSimilarity(similarity=(nodes_jaccard + edges_jaccard) / 2.0, nodes_jaccard=nodes_jaccard, edges_jaccard=edges_jaccard)


def preprocess_tfidf(text: str, *, lowercase: bool = True, remove_punct: bool = True) -> str:
    """Prepare text for TF-IDF vectorization."""

    if not isinstance(text, str):
        logger.warning("preprocess_tfidf received non-string input: %s. Returning empty string.", type(text))
        return ""
    processed_text = text.lower() if lowercase else text
    processed_text = re.sub(r"[^\w\s]", " ", processed_text) if remove_punct else processed_text
    return processed_text.strip()


def _build_error_lexical_features(student_answers: list[str]) -> LexicalFeaturesAnalysis:
    """Build the standard lexical error payload."""

    error_feature = LexicalClusterFeature(coph_min=0.0, coph_mean=0.0, coph_max=0.0, cluster_label=-1, cluster_size=0, is_outlier=1, silhouette=0.0)
    return LexicalFeaturesAnalysis(student_features=[error_feature for _ in student_answers])


def extract_lexical_features(
    model_answers: list[str],
    student_answers: list[str],
    linkage_method: str = "average",
    distance_metric: str = "sqeuclidean",
    cluster_dist_thresh: float = 0.5,
) -> LexicalFeaturesAnalysis:
    """Extract clustering-derived lexical features for student answers."""

    if not model_answers or not student_answers:
        logger.warning("extract_lexical_features: model_answers or student_answers list is empty. Returning empty features.")
        return LexicalFeaturesAnalysis(student_features=[])

    all_texts = [preprocess_tfidf(text) for text in model_answers + student_answers]
    if not any(all_texts):
        logger.warning("All texts are empty after preprocessing in extract_lexical_features. Cannot compute TF-IDF.")
        return LexicalFeaturesAnalysis(student_features=[])

    try:
        tfidf_matrix = TfidfVectorizer().fit_transform(all_texts).toarray()
    except ValueError:
        logger.exception("TF-IDF Vectorization error in extract_lexical_features.")
        return LexicalFeaturesAnalysis(student_features=[])

    if tfidf_matrix.shape[0] < 2 or tfidf_matrix.shape[1] == 0:
        logger.warning("Not enough samples or features for clustering-based lexical features.")
        return _build_error_lexical_features(student_answers)

    pairwise_distances_condensed = pdist(tfidf_matrix, metric=distance_metric)  # type: ignore[arg-type]
    try:
        linkage_matrix = linkage(pairwise_distances_condensed, method=linkage_method)
    except ValueError:
        logger.exception("Linkage error in extract_lexical_features.")
        return _build_error_lexical_features(student_answers)

    try:
        _coeff, cophenetic_distances = cophenet(linkage_matrix, pairwise_distances_condensed)
    except Exception:
        logger.exception("Cophenet calculation error. Using zero matrix for cophenetic distances.")
        cophenetic_distances = np.zeros_like(pairwise_distances_condensed)

    cophenetic_matrix = squareform(cophenetic_distances)
    cluster_labels = fcluster(linkage_matrix, t=cluster_dist_thresh, criterion="distance")
    num_total_texts = len(all_texts)
    silhouette_values = (
        silhouette_samples(tfidf_matrix, cluster_labels, metric=distance_metric)
        if 1 < len(np.unique(cluster_labels)) < num_total_texts
        else np.zeros(num_total_texts)
    )

    num_models = len(model_answers)
    student_features: list[LexicalClusterFeature] = []
    for index, _student_text in enumerate(student_answers):
        global_index = num_models + index
        student_cophenetic = cophenetic_matrix[global_index, :num_models]
        cluster_label = int(cluster_labels[global_index].item())
        cluster_size = int((cluster_labels == cluster_label).sum())
        student_features.append(
            LexicalClusterFeature(
                coph_min=float(student_cophenetic.min()) if student_cophenetic.size > 0 else 0.0,
                coph_mean=float(student_cophenetic.mean()) if student_cophenetic.size > 0 else 0.0,
                coph_max=float(student_cophenetic.max()) if student_cophenetic.size > 0 else 0.0,
                cluster_label=cluster_label,
                cluster_size=cluster_size,
                is_outlier=int(cluster_size == 1),
                silhouette=float(silhouette_values[global_index].item()),
            ),
        )
    return LexicalFeaturesAnalysis(student_features=student_features)


__all__ = [
    "calculate_semantic_graph_similarity_spacy",
    "create_semantic_graph_spacy",
    "extract_lexical_features",
    "preprocess_tfidf",
]
