"""Tests for scoring runtime loading."""

from __future__ import annotations

from types import SimpleNamespace

from essay_scoring.scoring.runtime import _load_module, load_scoring_runtime


def test_load_module_imports_named_module() -> None:
    """The import helper should return the requested module."""

    module = _load_module("math")

    assert module.__name__ == "math"


def test_load_scoring_runtime_collects_legacy_dependencies(monkeypatch) -> None:
    """The runtime loader should gather the expected objects from legacy modules."""

    fake_modules = {
        "app_types": SimpleNamespace(SinglePairAnalysisInput="input-class"),
        "keyword_matcher": SimpleNamespace(KeywordMatcher="keyword-matcher"),
        "key_word_match": SimpleNamespace(SimilarityCalculator="similarity-calculator"),
        "pos_score": SimpleNamespace(score_pos="pos-score"),
        "semantic_match": SimpleNamespace(SemanticCosineSimilarity="semantic-similarity"),
        "settings": SimpleNamespace(
            amr_calculator="amr-calculator",
            semantic_model="semantic-model",
            settings="settings-object",
            similarity_config="similarity-config",
        ),
        "text_features": SimpleNamespace(run_single_pair_text_analysis="text-analysis"),
    }

    monkeypatch.setattr(
        "essay_scoring.scoring.runtime._load_module",
        lambda module_name: fake_modules[module_name],
    )

    runtime = load_scoring_runtime()

    assert runtime.amr_calculator == "amr-calculator"
    assert runtime.keyword_matcher_class == "keyword-matcher"
    assert runtime.score_pos == "pos-score"
    assert runtime.semantic_model == "semantic-model"
    assert runtime.semantic_similarity_class == "semantic-similarity"
    assert runtime.settings == "settings-object"
    assert runtime.similarity_calculator_class == "similarity-calculator"
    assert runtime.similarity_config == "similarity-config"
    assert runtime.single_pair_analysis_input_class == "input-class"
    assert runtime.run_single_pair_text_analysis == "text-analysis"
