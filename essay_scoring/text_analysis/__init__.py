"""Text-analysis exports."""

from essay_scoring.text_analysis.analysis import run_full_text_analysis, run_single_pair_text_analysis
from essay_scoring.text_analysis.example import run_text_analysis_example
from essay_scoring.text_analysis.graph import build_graph_efficiently, calculate_graph_similarity, create_word_vectors, simple_tokenize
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
from essay_scoring.text_analysis.plagiarism import (
    build_ngram_index,
    calculate_overlap_coefficient,
    calculate_sorensen_dice_coefficient,
    compute_plagiarism_score_fast,
    get_char_by_char_equality_optimized,
    preprocess_sw,
    smith_waterman_window,
)
from essay_scoring.text_analysis.semantics import (
    calculate_semantic_graph_similarity_spacy,
    create_semantic_graph_spacy,
    extract_lexical_features,
    preprocess_tfidf,
)

__all__ = [
    "FullTextAnalysisInput",
    "FullTextAnalysisResult",
    "GraphMetrics",
    "LexicalClusterFeature",
    "LexicalFeaturesAnalysis",
    "SmithWatermanConfig",
    "SmithWatermanParams",
    "WordVectorCreationResult",
    "build_graph_efficiently",
    "build_ngram_index",
    "calculate_graph_similarity",
    "calculate_overlap_coefficient",
    "calculate_semantic_graph_similarity_spacy",
    "calculate_sorensen_dice_coefficient",
    "compute_plagiarism_score_fast",
    "create_semantic_graph_spacy",
    "create_word_vectors",
    "extract_lexical_features",
    "get_char_by_char_equality_optimized",
    "preprocess_sw",
    "preprocess_tfidf",
    "run_full_text_analysis",
    "run_single_pair_text_analysis",
    "run_text_analysis_example",
    "simple_tokenize",
    "smith_waterman_window",
]
