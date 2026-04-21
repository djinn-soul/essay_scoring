"""Tests for packaged classical-similarity support modules."""

from __future__ import annotations

import math
import numpy as np
from types import SimpleNamespace

import pytest

import essay_scoring.classic_similarity as classic_similarity
import essay_scoring.classic_similarity.bleu as bleu
import essay_scoring.classic_similarity.preprocessing as preprocessing
import essay_scoring.classic_similarity.tfidf as tfidf
from essay_scoring.classic_similarity.models import BleuResult
from essay_scoring.models import TfidfConfig


def _clear_support_caches() -> None:
    for cached_object in [
        preprocessing.get_default_stopwords,
        preprocessing.get_default_lemmatizer,
        preprocessing.get_default_stemmer,
        preprocessing.preprocess_text_base,
        preprocessing.tokenize_text,
        preprocessing.lemmatize_tokens,
        preprocessing.stem_tokens,
        preprocessing.filter_stopwords,
        bleu.BleuScorer._preprocess_bleu_text,
    ]:
        if hasattr(cached_object, "cache_clear"):
            cached_object.cache_clear()


def test_classic_similarity_exports_and_bleu_model() -> None:
    """Package exports should point at the packaged support implementations."""

    assert classic_similarity.BleuScorer is bleu.BleuScorer
    assert classic_similarity.TFIDFCalculator is tfidf.TFIDFCalculator
    assert classic_similarity.BleuResult is BleuResult

    assert BleuResult(score=0.5, cumulative_ngram_scores={1: 0.1}).score == 0.5
    with pytest.raises(ValueError):
        BleuResult(score=0.5, cumulative_ngram_scores={1: 1.5})


def test_preprocessing_resource_resolution_and_token_helpers(monkeypatch) -> None:
    """Preprocessing helpers should cover resource handling and token fallbacks."""

    _clear_support_caches()
    preprocessing._NLTK_DATA_DOWNLOADED.update({key: False for key in preprocessing._NLTK_DATA_DOWNLOADED})

    with pytest.warns(RuntimeWarning):
        assert preprocessing._ensure_nltk_data("unknown") is False

    preprocessing._NLTK_DATA_DOWNLOADED["punkt"] = True
    assert preprocessing._ensure_nltk_data("punkt") is True
    preprocessing._NLTK_DATA_DOWNLOADED["punkt"] = False

    monkeypatch.setattr(preprocessing.nltk.data, "find", lambda resource: resource)
    assert preprocessing._ensure_nltk_data("punkt") is True

    state = {"downloaded": False}

    def find_with_download(resource: str) -> str:
        if state["downloaded"]:
            return resource
        raise LookupError(resource)

    monkeypatch.setattr(preprocessing.nltk.data, "find", find_with_download)
    monkeypatch.setattr(preprocessing.nltk, "download", lambda resource, download_dir=None, quiet=True: state.update(downloaded=True))
    preprocessing._NLTK_DATA_DOWNLOADED["wordnet"] = False
    assert preprocessing._ensure_nltk_data("wordnet") is True

    monkeypatch.setattr(preprocessing.nltk.data, "find", lambda resource: (_ for _ in ()).throw(LookupError(resource)))
    monkeypatch.setattr(preprocessing.nltk, "download", lambda resource, download_dir=None, quiet=True: (_ for _ in ()).throw(RuntimeError("boom")))
    preprocessing._NLTK_DATA_DOWNLOADED["omw-1.4"] = False
    with pytest.warns(RuntimeWarning):
        assert preprocessing._ensure_nltk_data("omw-1.4") is False

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "_ensure_nltk_data", lambda resource_name, download_dir=None: resource_name == "stopwords")
    monkeypatch.setattr(preprocessing, "stopwords", SimpleNamespace(words=lambda language: ["the", "and"]))
    assert preprocessing.get_default_stopwords() == {"the", "and"}

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "_ensure_nltk_data", lambda resource_name, download_dir=None: False)
    assert preprocessing.get_default_stopwords() == set()
    with pytest.warns(RuntimeWarning):
        assert preprocessing.get_default_lemmatizer() is not None
    assert preprocessing.get_default_stemmer().stem("running") == "run"

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "_ensure_nltk_data", lambda resource_name, download_dir=None: True)
    assert preprocessing.get_default_lemmatizer() is not None

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "_ensure_nltk_data", lambda resource_name, download_dir=None: True)
    monkeypatch.setattr(preprocessing, "word_tokenize", lambda text: text.split())
    assert preprocessing.preprocess_text_base("Hello, World!") == "hello world"
    assert preprocessing.preprocess_text_base(7) == ""
    assert preprocessing.tokenize_text("Hello world") == ("hello", "world")
    assert preprocessing.tokenize_text(7) == ()

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "_ensure_nltk_data", lambda resource_name, download_dir=None: True)
    monkeypatch.setattr(preprocessing, "word_tokenize", lambda text: (_ for _ in ()).throw(RuntimeError("boom")))
    assert preprocessing.tokenize_text("Hello world") == ("hello", "world")

    class GoodLemmatizer:
        @staticmethod
        def lemmatize(token: str) -> str:
            return token.rstrip("s")

    class BadLemmatizer:
        @staticmethod
        def lemmatize(token: str) -> str:
            raise RuntimeError("boom")

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "get_default_lemmatizer", lambda: GoodLemmatizer())
    assert preprocessing.lemmatize_tokens(("cats", "dogs")) == ("cat", "dog")
    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "get_default_lemmatizer", lambda: BadLemmatizer())
    assert preprocessing.lemmatize_tokens(("cats",)) == ("cats",)
    assert preprocessing.stem_tokens(("running",)) == ("run",)

    _clear_support_caches()
    monkeypatch.setattr(preprocessing, "get_default_stopwords", lambda: {"the"})
    assert preprocessing.filter_stopwords(("the", "cat", "!"), frozenset({"the"})) == ("cat",)
    assert preprocessing.filter_stopwords(("the", "cat"), None) == ("cat",)


def test_tfidf_calculator_paths(monkeypatch) -> None:
    """TF-IDF helper should cover tokenizer, zero-vector, NaN, and failure branches."""

    monkeypatch.setattr(tfidf, "tokenize_text", lambda text: ("cats", "run"))
    monkeypatch.setattr(tfidf, "lemmatize_tokens", lambda tokens: ("cat", "run"))
    monkeypatch.setattr(tfidf, "filter_stopwords", lambda tokens, stop_words: ("cat",))

    no_tokenizer = tfidf.TFIDFCalculator(
        use_lemmatization=False,
        use_stopwords=False,
        stop_words=set(),
        tfidf_config=TfidfConfig(),
    )
    assert no_tokenizer._build_tokenizer() is None

    with_tokenizer = tfidf.TFIDFCalculator(
        use_lemmatization=True,
        use_stopwords=True,
        stop_words={"the"},
        tfidf_config=TfidfConfig(),
    )
    assert with_tokenizer._build_tokenizer()("Cats run") == ["cat"]

    monkeypatch.setattr(with_tokenizer.vectorizer, "fit_transform", lambda texts: (_ for _ in ()).throw(RuntimeError("boom")))
    failed_matrix = with_tokenizer.fit_transform(["a", "b"])
    assert failed_matrix.shape == (2, 0)

    monkeypatch.setattr(with_tokenizer, "fit_transform", lambda texts: tfidf.csr_matrix((2, 0), dtype=float))
    assert with_tokenizer.calculate_metrics_pairwise("", "")["tfidf_cosine_similarity"] == 1.0
    assert math.isinf(with_tokenizer.calculate_metrics_pairwise("a", "b")["tfidf_euclidean_distance"])

    class FakeMatrix:
        shape = (2, 1)

        @staticmethod
        def toarray():
            return np.array([[0.0], [0.0]])

    monkeypatch.setattr(with_tokenizer, "fit_transform", lambda texts: FakeMatrix())
    monkeypatch.setattr(tfidf, "cosine_similarity", lambda matrix: np.array([[float("nan"), float("nan")], [float("nan"), float("nan")]]))
    zero_presence_metrics = with_tokenizer.calculate_metrics_pairwise("", "")
    assert zero_presence_metrics["tfidf_cosine_similarity"] == 1.0
    assert zero_presence_metrics["tfidf_jaccard_distance"] == 0.0

    class DenseMatrix:
        shape = (2, 2)

        @staticmethod
        def toarray():
            return np.array([[1.0, 0.0], [0.0, 1.0]])

    monkeypatch.setattr(with_tokenizer, "fit_transform", lambda texts: DenseMatrix())
    monkeypatch.setattr(tfidf, "cosine_similarity", lambda matrix: np.array([[1.0, 0.25], [0.25, 1.0]]))
    monkeypatch.setattr(
        tfidf,
        "pairwise_distances",
        lambda matrix, metric=None: np.array(
            [[0.0, float("nan") if metric == "jaccard" else 2.0], [float("nan") if metric == "jaccard" else 2.0, 0.0]],
        ),
    )
    dense_metrics = with_tokenizer.calculate_metrics_pairwise("a", "b")
    assert dense_metrics["tfidf_cosine_similarity"] == 0.25
    assert dense_metrics["tfidf_jaccard_distance"] == 1.0

    monkeypatch.setattr(with_tokenizer, "fit_transform", lambda texts: (_ for _ in ()).throw(RuntimeError("boom")))
    failed_metrics = with_tokenizer.calculate_metrics_pairwise("a", "b")
    assert failed_metrics == {
        "tfidf_cosine_similarity": None,
        "tfidf_euclidean_distance": None,
        "tfidf_manhattan_distance": None,
        "tfidf_jaccard_distance": None,
        "tfidf_hamming_distance": None,
        "tfidf_minkowski_distance": None,
    }


def test_bleu_and_bm25_helpers(monkeypatch) -> None:
    """BLEU and BM25 helpers should cover success and fallback paths."""

    _clear_support_caches()
    monkeypatch.setattr(bleu, "tokenize_text", lambda text: ("cats", "run"))
    monkeypatch.setattr(bleu, "lemmatize_tokens", lambda tokens: ("cat", "run"))
    scorer = bleu.BleuScorer(stop_words={"the"}, lemmatizer=object(), smoothing_function=lambda *args, **kwargs: None)
    assert scorer._preprocess_bleu_text("Cats run", scorer.lemmatizer, scorer.frozen_stop_words) == ("cat", "run")
    assert scorer._calculate_bleu([["a"]], [], (1.0,)) == 0.0

    monkeypatch.setattr(bleu, "sentence_bleu", lambda **kwargs: (_ for _ in ()).throw(ZeroDivisionError()))
    assert scorer._calculate_bleu([["a"]], ["b"], (1.0,)) == 0.0
    monkeypatch.setattr(bleu, "sentence_bleu", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    assert scorer._calculate_bleu([["a"]], ["b"], (1.0,)) == 0.0
    monkeypatch.setattr(bleu, "sentence_bleu", lambda **kwargs: 0.75)
    result = scorer.score_all_ngrams(["reference"], "hypothesis", max_n=2)
    assert result.score == 0.75
    assert result.cumulative_ngram_scores == {1: 0.75, 2: 0.75}
    assert scorer.score_all_ngrams([], "hypothesis").score == 0.0

    monkeypatch.setattr(bleu.BleuScorer, "_preprocess_bleu_text", staticmethod(lambda text, lemmatizer, stop_words: ()))
    assert scorer.score_all_ngrams(["reference"], "hypothesis").score == 0.0

    monkeypatch.setattr(bleu, "_bm25_available", False)
    assert bleu.calculate_bm25("a", "b") is None

    monkeypatch.setattr(bleu, "_bm25_available", True)
    monkeypatch.setattr(bleu, "tokenize_text", lambda text: ())
    assert bleu.calculate_bm25("a", "b") == 0.0

    class EmptyScoreBM25:
        def __init__(self, corpus: list[list[str]]) -> None:
            self.corpus = corpus

        @staticmethod
        def get_scores(query: list[str]) -> list[float]:
            return []

    monkeypatch.setattr(bleu, "tokenize_text", lambda text: ("token",))
    monkeypatch.setattr(bleu, "BM25", EmptyScoreBM25)
    assert bleu.calculate_bm25("a", "b") == 0.0

    class GoodBM25:
        def __init__(self, corpus: list[list[str]]) -> None:
            self.corpus = corpus

        @staticmethod
        def get_scores(query: list[str]) -> list[float]:
            return [1.25]

    monkeypatch.setattr(bleu, "BM25", GoodBM25)
    assert bleu.calculate_bm25("a", "b") == 1.25
    monkeypatch.setattr(bleu, "BM25", lambda corpus: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bleu.calculate_bm25("a", "b") is None
