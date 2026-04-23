"""Graph-oriented text-analysis helpers."""

from __future__ import annotations

import logging
import re
import time

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix as ScipyCSRMatrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from essay_scoring.models import GraphSimilarityOutput
from essay_scoring.text_analysis.models import WordVectorCreationResult

logger = logging.getLogger(__name__)


def simple_tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, and split text."""

    if not isinstance(text, str):
        logger.warning("simple received non-string input: %s. Returning empty list.", type(text))
        return []
    return [token for token in re.sub(r"[^\w\s]", "", text.lower()).split() if token]


def create_word_vectors(texts: list[str]) -> WordVectorCreationResult:
    """Create a sparse word-document matrix from valid texts."""

    vectorizer = CountVectorizer(tokenizer=simple_tokenize, token_pattern=None)
    valid_texts = [text for text in texts if isinstance(text, str) and text.strip()]
    if not valid_texts:
        logger.warning("create_word_vectors: No valid texts provided. Returning empty result.")
        return WordVectorCreationResult()

    try:
        word_matrix: ScipyCSRMatrix = vectorizer.fit_transform(valid_texts)
        words = vectorizer.get_feature_names_out().tolist()
        return WordVectorCreationResult(word_matrix_csr_scipy=word_matrix, words_vocabulary=words)
    except Exception:
        logger.exception("Error in create_word_vectors during vectorization.")
        return WordVectorCreationResult()


def build_graph_efficiently(word_matrix_result: WordVectorCreationResult) -> nx.Graph:
    """Build a word co-occurrence graph using cosine similarity between word vectors."""

    if word_matrix_result.word_matrix_csr_scipy is None or not word_matrix_result.words_vocabulary:
        logger.warning("build_graph_efficiently: empty matrix or vocabulary. Returning empty graph.")
        return nx.Graph()

    word_matrix = word_matrix_result.word_matrix_csr_scipy
    words = word_matrix_result.words_vocabulary
    logger.info("Building graph for %d words...", len(words))
    start_time = time.time()
    try:
        word_vectors: np.ndarray = word_matrix.T.toarray()
    except MemoryError:
        logger.exception("MemoryError converting sparse matrix to dense for graph building.")
        return nx.Graph()

    if word_vectors.shape[0] == 0:
        logger.warning("Word vectors are empty. Returning empty graph.")
        return nx.Graph()

    similarity_matrix = cosine_similarity(word_vectors)
    graph = nx.Graph()
    graph.add_nodes_from(words)
    for index_a in range(len(words)):
        for index_b in range(index_a + 1, len(words)):
            similarity = similarity_matrix[index_a, index_b]
            if similarity > 0.01:
                graph.add_edge(words[index_a], words[index_b], weight=similarity)

    logger.info(
        "Graph building finished. Total time: %.2fs. Nodes: %d, Edges: %d",
        time.time() - start_time,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    return graph


def calculate_graph_similarity(graph: nx.Graph, text1: str, text2: str) -> GraphSimilarityOutput:
    """Score similarity as the density of the common-word subgraph."""

    common_words = list(set(simple_tokenize(text1)).intersection(simple_tokenize(text2)).intersection(graph.nodes))
    if not common_words:
        return GraphSimilarityOutput(similarity_score=0.0, subgraph_nodes=0, subgraph_edges=0, message="No common words in graph.")

    subgraph = graph.subgraph(common_words)
    sub_nodes = subgraph.number_of_nodes()
    sub_edges = subgraph.number_of_edges()
    if sub_nodes < 2:
        return GraphSimilarityOutput(
            similarity_score=0.0,
            subgraph_nodes=sub_nodes,
            subgraph_edges=sub_edges,
            message=f"Subgraph has < 2 nodes ({sub_nodes}), so density is considered 0.",
        )

    try:
        density = nx.density(subgraph)
        density_value = 0.0 if np.isnan(density) else float(density)
        return GraphSimilarityOutput(
            similarity_score=density_value,
            subgraph_nodes=sub_nodes,
            subgraph_edges=sub_edges,
            subgraph_density=density_value,
            message=f"Subgraph successfully created: {sub_nodes} nodes, {sub_edges} edges.",
        )
    except ZeroDivisionError:
        return GraphSimilarityOutput(
            similarity_score=0.0,
            subgraph_nodes=sub_nodes,
            subgraph_edges=sub_edges,
            subgraph_density=0.0,
            message="Density calculation failed due to ZeroDivisionError (unexpected for N >= 2).",
        )


__all__ = [
    "build_graph_efficiently",
    "calculate_graph_similarity",
    "create_word_vectors",
    "simple_tokenize",
]
