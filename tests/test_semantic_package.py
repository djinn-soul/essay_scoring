"""Tests for the packaged semantic similarity module."""

from __future__ import annotations

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest

import essay_scoring.semantic as semantic_exports
import essay_scoring.semantic.calculator as semantic_calculator
import essay_scoring.semantic.example as semantic_example
from essay_scoring.semantic.constants import (
    ALLOWED_METRICS_MAP,
    BAD_SIMILARITY_SCORE,
    DEFAULT_DISTANCE_THRESHOLD,
    GOOD_SIMILARITY_SCORE,
    METRIC_COSINE,
    METRIC_EUCLIDEAN,
    METRIC_MANHATTAN,
)
from essay_scoring.semantic.models import SimilarityScores

torch = semantic_calculator.torch


class FakeSentenceTransformerBase:
    """Base class used to satisfy isinstance checks in tests."""


class FakeModel(FakeSentenceTransformerBase):
    """Configurable fake model for semantic calculator tests."""

    def __init__(
        self,
        responses: list[object] | None = None,
        *,
        config_name: str | None = None,
        st_config_name: str | None = None,
        name_or_path: str | None = None,
        raise_error: bool = False,
    ) -> None:
        self.responses = list(responses or [])
        self.raise_error = raise_error
        self.calls: list[tuple[object, dict[str, object]]] = []
        if config_name is not None:
            self.config = SimpleNamespace(name=config_name)
        if st_config_name is not None:
            self._model_config = {"name": st_config_name}
        if name_or_path is not None:
            self.name_or_path = name_or_path

    def encode(self, value: object, **kwargs: object) -> object:
        self.calls.append((value, kwargs))
        if self.raise_error:
            raise RuntimeError("boom")
        return self.responses.pop(0)


def test_semantic_exports_and_models() -> None:
    """The semantic package should expose the packaged implementations."""

    assert semantic_exports.SemanticCosineSimilarity is semantic_calculator.SemanticCosineSimilarity
    assert semantic_exports.SimilarityScores is SimilarityScores
    assert semantic_exports.METRIC_COSINE == METRIC_COSINE
    assert semantic_exports.ALLOWED_METRICS_MAP is ALLOWED_METRICS_MAP

    scores = SimilarityScores(cosine=0.5, euclidean=1.5, extra_field="ignored")
    assert scores.model_dump(by_alias=True) == {
        METRIC_COSINE: 0.5,
        METRIC_EUCLIDEAN: 1.5,
        METRIC_MANHATTAN: None,
    }


def test_semantic_calculator_validation_resolution_and_embeddings(monkeypatch, caplog) -> None:
    """The calculator should validate inputs and handle embedding edge cases."""

    monkeypatch.setattr(semantic_calculator, "SentenceTransformer", FakeSentenceTransformerBase)

    model_with_config = FakeModel([torch.tensor([[1.0, 2.0]])], config_name="config-name")
    calculator = semantic_calculator.SemanticCosineSimilarity(model_with_config, chunk_size=5, overlap=1, batch_size=2)
    assert semantic_calculator._resolve_model_name(model_with_config) == "config-name"
    assert torch.equal(calculator._get_aggregated_embedding("hello"), torch.tensor([1.0, 2.0]))

    model_with_st_config = FakeModel([torch.tensor(3.0)], st_config_name="st-config-name")
    assert semantic_calculator._resolve_model_name(model_with_st_config) == "st-config-name"
    scalar_calc = semantic_calculator.SemanticCosineSimilarity(model_with_st_config, chunk_size=5, overlap=1, batch_size=2)
    assert torch.equal(scalar_calc._get_aggregated_embedding("tiny"), torch.tensor([3.0]))

    model_with_name_or_path = FakeModel([torch.tensor([[0.0, 1.0]])], name_or_path="model/path")
    assert semantic_calculator._resolve_model_name(model_with_name_or_path) == "model/path"

    model_with_fallback_name = FakeModel([torch.tensor([[0.0, 1.0]])])
    assert semantic_calculator._resolve_model_name(model_with_fallback_name) == "FakeModel"

    with pytest.raises(TypeError):
        semantic_calculator.SemanticCosineSimilarity(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        semantic_calculator.SemanticCosineSimilarity(model_with_config, chunk_size="3")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        semantic_calculator.SemanticCosineSimilarity(model_with_config, chunk_size=4, overlap=-1)
    with pytest.raises(ValueError):
        semantic_calculator.SemanticCosineSimilarity(model_with_config, chunk_size=4, overlap=4)
    with pytest.raises(ValueError):
        semantic_calculator.SemanticCosineSimilarity(model_with_config, batch_size=0)

    with caplog.at_level(logging.WARNING):
        assert calculator._get_aggregated_embedding("   ") is None
        assert calculator._get_aggregated_embedding(7) is None  # type: ignore[arg-type]
        assert calculator._resolve_requested_metrics(None) == {METRIC_COSINE}
        assert calculator._resolve_requested_metrics(["COSINE", "bad"]) == {METRIC_COSINE}
    assert "Unknown metric 'bad' requested" in caplog.text

    chunk_model = FakeModel([torch.tensor([[1.0, 0.0], [0.0, 1.0]])])
    chunk_calc = semantic_calculator.SemanticCosineSimilarity(chunk_model, chunk_size=4, overlap=1, batch_size=1)
    chunk_embedding = chunk_calc._get_aggregated_embedding("abcdefgh")
    assert torch.equal(chunk_embedding, torch.tensor([0.5, 0.5]))
    assert chunk_model.calls[0][0] == ["abcd", "defg", "gh"]
    assert chunk_model.calls[0][1]["show_progress_bar"] is True

    empty_chunk_model = FakeModel([torch.tensor([])])
    empty_chunk_calc = semantic_calculator.SemanticCosineSimilarity(empty_chunk_model, chunk_size=4, overlap=1, batch_size=2)
    assert empty_chunk_calc._get_aggregated_embedding("abcdefgh") is None

    failing_model = FakeModel([], raise_error=True)
    failing_calc = semantic_calculator.SemanticCosineSimilarity(failing_model, chunk_size=5, overlap=1, batch_size=2)
    assert failing_calc._get_aggregated_embedding("hello") is None


def test_semantic_calculator_similarity_flows(monkeypatch, caplog) -> None:
    """Similarity calculation should cover early exits and failure paths."""

    monkeypatch.setattr(semantic_calculator, "SentenceTransformer", FakeSentenceTransformerBase)
    calculator = semantic_calculator.SemanticCosineSimilarity(FakeModel([torch.tensor([[1.0, 0.0]])]))

    identical = calculator.calculate_similarity("same", "same", [METRIC_COSINE, METRIC_EUCLIDEAN, METRIC_MANHATTAN])
    assert identical == SimilarityScores(cosine=1.0, euclidean=0.0, manhattan=0.0)

    both_empty = calculator.calculate_similarity("", "   ", [METRIC_EUCLIDEAN])
    assert both_empty == SimilarityScores(euclidean=0.0)

    no_metrics = calculator.calculate_similarity("alpha", "beta", [])
    assert no_metrics == SimilarityScores()

    with caplog.at_level(logging.WARNING):
        assert calculator.calculate_similarity("alpha", "", [METRIC_COSINE]) is None
    assert "One input text is empty while the other is not." in caplog.text

    metric_scores = calculator._calculate_metrics_for_embeddings(
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        {METRIC_COSINE, METRIC_EUCLIDEAN, METRIC_MANHATTAN},
    )
    assert metric_scores.cosine == pytest.approx(0.0)
    assert metric_scores.euclidean == pytest.approx(2 ** 0.5)
    assert metric_scores.manhattan == pytest.approx(2.0)

    monkeypatch.setattr(calculator, "_get_aggregated_embedding", lambda text: None if text == "alpha" else torch.tensor([1.0]))
    assert calculator.calculate_similarity("alpha", "beta", [METRIC_COSINE]) is None

    monkeypatch.setattr(calculator, "_get_aggregated_embedding", lambda text: torch.tensor([[1.0]]))
    assert calculator.calculate_similarity("alpha", "beta", [METRIC_COSINE]) is None

    def raise_from_metrics(*args: object, **kwargs: object) -> SimilarityScores:
        raise RuntimeError("metric failure")

    monkeypatch.setattr(calculator, "_get_aggregated_embedding", lambda text: torch.tensor([1.0]))
    monkeypatch.setattr(calculator, "_calculate_metrics_for_embeddings", raise_from_metrics)
    assert calculator.calculate_similarity("alpha", "beta", [METRIC_COSINE]) is None


def test_semantic_example_helpers_and_runner(monkeypatch, capsys) -> None:
    """Example helpers should cover logging, formatting, device selection, and the runner."""

    monkeypatch.setattr(semantic_example.torch.backends, "mps", SimpleNamespace(is_available=lambda: False), raising=False)
    monkeypatch.setattr(semantic_example.torch.cuda, "is_available", lambda: False)
    assert semantic_example._select_device() == "cpu"

    monkeypatch.setattr(semantic_example.torch.cuda, "is_available", lambda: True)
    assert semantic_example._select_device() == "cuda"

    monkeypatch.setattr(semantic_example.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(semantic_example.torch.backends, "mps", SimpleNamespace(is_available=lambda: True), raising=False)
    assert semantic_example._select_device() == "mps"

    assert semantic_example._format_scores(SimilarityScores()) == "No metrics calculated or returned an empty set."
    assert "[green]" in semantic_example._format_scores(SimilarityScores(cosine=GOOD_SIMILARITY_SCORE + 0.1))
    assert "[yellow]" in semantic_example._format_scores(SimilarityScores(cosine=(GOOD_SIMILARITY_SCORE + BAD_SIMILARITY_SCORE) / 2))
    assert "[red]" in semantic_example._format_scores(SimilarityScores(cosine=BAD_SIMILARITY_SCORE - 0.1))
    assert "[green]" in semantic_example._format_scores(SimilarityScores(euclidean=DEFAULT_DISTANCE_THRESHOLD - 0.1))
    assert "[yellow]" in semantic_example._format_scores(SimilarityScores(euclidean=0.8))
    assert "[red]" in semantic_example._format_scores(SimilarityScores(euclidean=1.2))

    console_module = ModuleType("rich.console")
    logging_module = ModuleType("rich.logging")

    class FakeConsole:
        def __init__(self, **_: object) -> None:
            self.print_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def print(self, *args: object, **kwargs: object) -> None:
            self.print_calls.append((args, kwargs))

    class FakeRichHandler(logging.Handler):
        def __init__(self, **_: object) -> None:
            super().__init__()

        def emit(self, record: logging.LogRecord) -> None:
            return None

    console_module.Console = FakeConsole
    logging_module.RichHandler = FakeRichHandler
    monkeypatch.setitem(sys.modules, "rich.console", console_module)
    monkeypatch.setitem(sys.modules, "rich.logging", logging_module)
    console, separator = semantic_example._configure_example_logging()
    assert isinstance(console, FakeConsole)
    separator()
    assert console.print_calls[0][0][0] == "-" * 60

    monkeypatch.setitem(sys.modules, "rich.console", None)
    monkeypatch.setitem(sys.modules, "rich.logging", None)
    console, separator = semantic_example._configure_example_logging()
    assert console is None
    separator()

    monkeypatch.setattr(semantic_example, "_configure_example_logging", lambda: (None, lambda: None))
    monkeypatch.setattr(semantic_example, "_select_device", lambda: "cpu")

    class FakeExampleModel:
        def __init__(self, model_name: str, device: str) -> None:
            self.model_name = model_name
            self.device = device

    class FakeExampleCalculator:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def calculate_similarity(
            self,
            text1: str,
            text2: str,
            metrics_to_calculate: list[str] | None = None,
        ) -> SimilarityScores | None:
            if text2 == "":
                return None
            if metrics_to_calculate == []:
                return SimilarityScores()
            return SimilarityScores(cosine=0.9)

    monkeypatch.setattr(semantic_example, "SentenceTransformer", FakeExampleModel)
    monkeypatch.setattr(semantic_example, "SemanticCosineSimilarity", FakeExampleCalculator)

    results = semantic_example.run_semantic_similarity_example()
    assert len(results) == 8
    assert results[4][1] is None
    assert isinstance(results[0][1], SimilarityScores)
    assert "Running Semantic Similarity Example..." in capsys.readouterr().out
