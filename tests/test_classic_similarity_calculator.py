"""Tests for the packaged classical-similarity calculator layer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import essay_scoring.classic_similarity as classic_similarity
import essay_scoring.classic_similarity.calculator as classic_calculator
import essay_scoring.classic_similarity.example as classic_example
from essay_scoring.models import SimilarityCalculatorConfig, SimilarityMetrics, TfidfConfig


class FakeFuture:
    """Simple fake future for executor tests."""

    def __init__(self, value: object = None, error: Exception | None = None) -> None:
        self.value = value
        self.error = error

    def result(self) -> object:
        if self.error:
            raise self.error
        return self.value


def test_classic_similarity_calculator_init_and_single_pair(monkeypatch, caplog) -> None:
    """Calculator init and single-pair scoring should cover nominal and error paths."""

    ensure_calls: list[str] = []
    monkeypatch.setattr(classic_calculator, "_ensure_nltk_data", lambda resource: ensure_calls.append(resource) or True)
    monkeypatch.setattr(classic_calculator, "get_default_stopwords", lambda: {"the"})
    monkeypatch.setattr(classic_calculator, "get_default_lemmatizer", lambda: "lemma")

    class FakeBleuScorer:
        def __init__(self, stop_words: set[str], lemmatizer: object, smoothing_function: object) -> None:
            self.stop_words = stop_words
            self.lemmatizer = lemmatizer

        @staticmethod
        def score_all_ngrams(text1: str, text2: str) -> SimpleNamespace:
            return SimpleNamespace(score=0.33)

    class FakeTFIDFCalculator:
        def __init__(self, **kwargs: object) -> None:
            self.vectorizer = SimpleNamespace(get_params=lambda deep=False: {"token_pattern": "x", "ngram_range": (1, 2), "max_df": 1.0, "min_df": 1})

        @staticmethod
        def calculate_metrics_pairwise(text1: str, text2: str) -> dict[str, float]:
            return {"tfidf_cosine_similarity": float("nan"), "tfidf_euclidean_distance": 2.0}

    monkeypatch.setattr(classic_calculator, "BleuScorer", FakeBleuScorer)
    monkeypatch.setattr(classic_calculator, "TFIDFCalculator", FakeTFIDFCalculator)
    monkeypatch.setattr(classic_calculator, "calculate_bm25", lambda text1, text2: 0.2)
    monkeypatch.setattr(classic_calculator, "NORMALIZED_LEVENSHTEIN", SimpleNamespace(similarity=lambda a, b: 0.1))
    monkeypatch.setattr(classic_calculator, "JARO_WINKLER", SimpleNamespace(similarity=lambda a, b: 0.2))
    monkeypatch.setattr(classic_calculator, "METRIC_LCS", SimpleNamespace(distance=lambda a, b: 0.3))
    monkeypatch.setattr(classic_calculator, "QGRAM_2", SimpleNamespace(distance=lambda a, b: 4.0))
    monkeypatch.setattr(classic_calculator, "QGRAM_3", SimpleNamespace(distance=lambda a, b: 5.0))
    monkeypatch.setattr(classic_calculator, "QGRAM_4", SimpleNamespace(distance=lambda a, b: 6.0))
    monkeypatch.setattr(classic_calculator, "SIM_COSINE_CHAR", SimpleNamespace(similarity=lambda a, b: 0.4))
    monkeypatch.setattr(classic_calculator, "SIM_JACCARD_CHAR", SimpleNamespace(similarity=lambda a, b: 0.5))
    monkeypatch.setattr(
        classic_calculator,
        "rapidfuzz_fuzz",
        SimpleNamespace(
            ratio=lambda a, b: 80,
            partial_ratio=lambda a, b: 70,
            token_set_ratio=lambda a, b: 60,
            token_sort_ratio=lambda a, b: 50,
            WRatio=lambda a, b: 40,
            QRatio=lambda a, b: 30,
        ),
    )
    monkeypatch.setattr(classic_calculator, "_fuzzywuzzy_available", True)
    monkeypatch.setattr(classic_calculator, "fuzzywuzzy_fuzz", SimpleNamespace(UQRatio=lambda a, b: 20, UWRatio=lambda a, b: 10))

    calculator = classic_calculator.SimilarityCalculator()
    assert ensure_calls == ["punkt", "stopwords", "wordnet", "omw-1.4"]
    result = calculator.calculate_single_pair("Alpha", "Beta")
    assert result.normalized_levenshtein == 0.1
    assert result.bleu_score == 0.33
    assert result.rfuzz_ratio == 0.8
    assert result.fz_uqratio == 0.2
    assert result.qgram4_distance == 0.0
    assert result.tfidf_cosine_similarity is None

    with caplog.at_level("WARNING"):
        assert calculator.calculate_single_pair("Alpha", 7) == SimilarityMetrics()  # type: ignore[arg-type]
    assert "Both texts must be strings" in caplog.text

    class BoomMetric:
        @staticmethod
        def similarity(a: str, b: str) -> float:
            raise RuntimeError("boom")

        @staticmethod
        def distance(a: str, b: str) -> float:
            raise RuntimeError("boom")

    monkeypatch.setattr(classic_calculator, "NORMALIZED_LEVENSHTEIN", BoomMetric())
    monkeypatch.setattr(classic_calculator, "rapidfuzz_fuzz", SimpleNamespace(ratio=lambda a, b: (_ for _ in ()).throw(RuntimeError("boom"))))
    monkeypatch.setattr(classic_calculator, "fuzzywuzzy_fuzz", SimpleNamespace(UQRatio=lambda a, b: (_ for _ in ()).throw(RuntimeError("boom"))))
    calculator.bleu_scorer = SimpleNamespace(score_all_ngrams=lambda text1, text2: (_ for _ in ()).throw(RuntimeError("boom")))
    calculator.tfidf_calculator = SimpleNamespace(calculate_metrics_pairwise=lambda text1, text2: {})
    errored = calculator.calculate_single_pair("Alpha", "Beta")
    assert errored.bm25 == 0.2


def test_classic_similarity_parallel_worker_and_example(monkeypatch, capsys) -> None:
    """Parallel execution helpers and example runner should stay wired to the package."""

    assert classic_similarity.SimilarityCalculator is classic_calculator.SimilarityCalculator
    real_similarity_calculator = classic_calculator.SimilarityCalculator

    monkeypatch.setattr(classic_calculator, "SimilarityCalculator", lambda config=None: SimpleNamespace(calculate_single_pair=lambda a, b: SimilarityMetrics(ratio=0.9)))
    assert classic_calculator._worker_calculate_single_pair({"use_stopwords": True}, "a", "b").ratio == 0.9

    captured_configs: list[object] = []

    class RecordingCalculator:
        def __init__(self, config=None) -> None:
            captured_configs.append(config)

        @staticmethod
        def calculate_single_pair(a: str, b: str) -> SimilarityMetrics:
            return SimilarityMetrics(ratio=0.5)

    monkeypatch.setattr(classic_calculator, "SimilarityCalculator", RecordingCalculator)
    assert classic_calculator._worker_calculate_single_pair({"tfidf_config": "bad"}, "a", "b").ratio == 0.5
    assert isinstance(captured_configs[-1], SimilarityCalculatorConfig)
    monkeypatch.setattr(classic_calculator, "SimilarityCalculator", real_similarity_calculator)

    class FakeExecutor:
        def __init__(self, max_workers=None) -> None:
            self.max_workers = max_workers
            self.futures: list[FakeFuture] = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def submit(self, func, config, text1, text2):
            future = FakeFuture(value=SimilarityMetrics(ratio=1.0 if text1 == "a" else 2.0))
            self.futures.append(future)
            return future

    monkeypatch.setattr(classic_calculator, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(classic_calculator, "as_completed", lambda futures_map: list(futures_map))
    calculator = classic_calculator.SimilarityCalculator(
        SimilarityCalculatorConfig(use_lemmatization=False, use_stopwords=False, tfidf_config=TfidfConfig()),
    )
    monkeypatch.setattr(calculator, "tfidf_calculator", SimpleNamespace(vectorizer=SimpleNamespace(get_params=lambda deep=False: {})))
    ordered = calculator.calculate_multiple_pairs([("a", "b"), ("c", "d")], max_workers=2)
    assert [metric.ratio for metric in ordered] == [1.0, 2.0]
    assert calculator.calculate_multiple_pairs([]) == []

    class ErrorExecutor(FakeExecutor):
        def submit(self, func, config, text1, text2):
            future = FakeFuture(error=RuntimeError("boom"))
            self.futures.append(future)
            return future

    monkeypatch.setattr(classic_calculator, "ProcessPoolExecutor", ErrorExecutor)
    errored = calculator.calculate_multiple_pairs([("a", "b")])
    assert errored == [SimilarityMetrics()]

    class BrokenExecutor:
        def __init__(self, max_workers=None) -> None:
            self.max_workers = max_workers

        def __enter__(self):
            raise RuntimeError("boom")

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(classic_calculator, "ProcessPoolExecutor", BrokenExecutor)
    assert calculator.calculate_multiple_pairs([("a", "b"), ("c", "d")]) == [SimilarityMetrics(), SimilarityMetrics()]

    class FakeExampleCalculator:
        def __init__(self, config=None) -> None:
            self.config = config

        @staticmethod
        def calculate_single_pair(text1: str, text2: str) -> SimilarityMetrics:
            return SimilarityMetrics(ratio=0.1)

        @staticmethod
        def calculate_multiple_pairs(pairs, max_workers=None) -> list[SimilarityMetrics]:
            return [SimilarityMetrics(ratio=0.2) for _ in pairs]

    monkeypatch.setattr(classic_example, "SimilarityCalculator", FakeExampleCalculator)
    monkeypatch.setattr(classic_example.os, "cpu_count", lambda: None)
    results = classic_example.run_classic_similarity_example()
    assert results["similar"].ratio == 0.1
    assert len(results["parallel"]) == 3
    assert "--- Example Script Finished ---" in capsys.readouterr().out
