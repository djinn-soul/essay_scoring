"""Similarity-related data models."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Essay(BaseModel):
    """An essay and its reference text."""

    text: str | list[str] = Field(
        ...,
        description="The essay text to be scored. Can be a single string or a list of strings.",
    )
    reference: str | list[str] = Field(
        ...,
        description="The reference text(s) to compare against. Can be a single string or a list of strings.",
    )


class SimilarityMetrics(BaseModel):
    """A collection of similarity and distance metrics between two texts."""

    ratio: Optional[float] = Field(default=0.0, description="SequenceMatcher ratio.")
    normalized_levenshtein: Optional[float] = Field(default=0.0, description="Normalized Levenshtein similarity.")
    jaro_winkler: Optional[float] = Field(default=0.0, description="Jaro-Winkler similarity.")
    metric_lcs_similarity: Optional[float] = Field(default=0.0, description="Metric LCS similarity.")
    qgram2_distance: Optional[float] = Field(default=0.0, description="Character bigram Q-gram distance.")
    qgram3_distance: Optional[float] = Field(default=0.0, description="Character trigram Q-gram distance.")
    qgram4_distance: Optional[float] = Field(default=0.0, description="Character 4-gram Q-gram distance.")
    cosine_char_2gram: Optional[float] = Field(default=0.0, description="Character bigram cosine similarity.")
    jaccard_char_2gram: Optional[float] = Field(default=0.0, description="Character bigram Jaccard similarity.")
    rfuzz_ratio: Optional[float] = Field(default=0.0, description="RapidFuzz ratio.")
    rfuzz_partial_ratio: Optional[float] = Field(default=0.0, description="RapidFuzz partial ratio.")
    rfuzz_token_set_ratio: Optional[float] = Field(default=0.0, description="RapidFuzz token set ratio.")
    rfuzz_token_sort_ratio: Optional[float] = Field(default=0.0, description="RapidFuzz token sort ratio.")
    rfuzz_wratio: Optional[float] = Field(default=0.0, description="RapidFuzz weighted ratio.")
    rfuzz_qratio: Optional[float] = Field(default=0.0, description="RapidFuzz quick ratio.")
    fz_uqratio: Optional[float] = Field(default=0.0, description="FuzzyWuzzy unicode quick ratio.")
    fz_uwratio: Optional[float] = Field(default=0.0, description="FuzzyWuzzy unicode weighted ratio.")
    bleu_score: Optional[float] = Field(default=0.0, description="BLEU score.")
    bm25: Optional[float] = Field(default=0.0, description="BM25 relevance score.")
    tfidf_cosine_similarity: Optional[float] = Field(default=0.0, description="TF-IDF cosine similarity.")
    tfidf_euclidean_distance: Optional[float] = Field(default=0.0, description="TF-IDF Euclidean distance.")
    tfidf_manhattan_distance: Optional[float] = Field(default=0.0, description="TF-IDF Manhattan distance.")
    tfidf_jaccard_distance: Optional[float] = Field(default=0.0, description="TF-IDF Jaccard distance.")
    tfidf_hamming_distance: Optional[float] = Field(default=0.0, description="TF-IDF Hamming distance.")
    tfidf_minkowski_distance: Optional[float] = Field(default=0.0, description="TF-IDF Minkowski distance.")


class TfidfConfig(BaseModel):
    """Configuration for TF-IDF vectorization."""

    token_pattern: str = Field(default=r"(?u)\b\w\w+\b", description="Regex describing valid tokens.")
    ngram_range: tuple[int, int] = Field(default=(1, 1), description="Minimum and maximum n-gram size.")
    max_df: float = Field(default=1.0, ge=0.0, le=1.0, description="Maximum document frequency threshold.")
    min_df: int = Field(default=1, ge=0, description="Minimum document frequency threshold.")


class SimilarityCalculatorConfig(BaseModel):
    """Configuration for the similarity calculator."""

    use_lemmatization: bool = Field(default=True, description="Whether to lemmatize input text.")
    use_stopwords: bool = Field(default=True, description="Whether to remove stop words.")
    custom_stop_words: Optional[list[str]] = Field(
        default=None,
        description="Additional stop words to use during preprocessing.",
    )
    tfidf_config: TfidfConfig = Field(default_factory=TfidfConfig, description="TF-IDF configuration.")
