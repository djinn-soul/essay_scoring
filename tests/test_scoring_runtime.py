"""Tests for scoring runtime loading."""

from __future__ import annotations

from types import SimpleNamespace

from essay_scoring.scoring.runtime import _load_module, load_scoring_runtime, prepare_reference


def test_load_module_imports_named_module() -> None:
    """The import helper should return the requested module."""

    module = _load_module("math")

    assert module.__name__ == "math"


def test_load_scoring_runtime_collects_packaged_dependencies(monkeypatch) -> None:
    """The runtime loader should gather the expected objects from packaged modules."""

    fake_modules = {
        "essay_scoring.models": SimpleNamespace(SinglePairAnalysisInput="input-class"),
        "essay_scoring.features.keyword_matcher": SimpleNamespace(KeywordMatcher="keyword-matcher"),
        "essay_scoring.classic_similarity": SimpleNamespace(SimilarityCalculator="similarity-calculator"),
        "essay_scoring.features.pos_score": SimpleNamespace(score_pos="pos-score"),
        "essay_scoring.semantic": SimpleNamespace(SemanticCosineSimilarity="semantic-similarity"),
        "essay_scoring.bootstrap.runtime": SimpleNamespace(
            amr_calculator="amr-calculator",
            semantic_model="semantic-model",
            spacy_model="spacy-model",
            settings="settings-object",
            similarity_config="similarity-config",
        ),
        "essay_scoring.text_analysis": SimpleNamespace(run_single_pair_text_analysis="text-analysis"),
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
    assert runtime.spacy_model == "spacy-model"
    assert runtime.semantic_similarity_class == "semantic-similarity"
    assert runtime.settings == "settings-object"
    assert runtime.similarity_calculator_class == "similarity-calculator"
    assert runtime.similarity_config == "similarity-config"
    assert runtime.single_pair_analysis_input_class == "input-class"
    assert runtime.run_single_pair_text_analysis == "text-analysis"


def test_prepare_reference_builds_cached_artifacts(monkeypatch) -> None:
    """prepare_reference should return reusable artifacts from existing module helpers."""

    class FakeKeywordMatcher:
        def __init__(self, config: object) -> None:
            self.config = config
            self.stop_words = {"and"}

        @staticmethod
        def _preprocess_text(text: str, stop_words: frozenset[str]) -> list[str]:
            assert stop_words == frozenset({"and"})
            return [token for token in text.lower().split() if token not in stop_words]

    class FakeSemanticSimilarity:
        def __init__(self, **_: object) -> None:
            self.called = True

        @staticmethod
        def _get_aggregated_embedding(text: str) -> str:
            return f"emb::{text}"

    fake_runtime = SimpleNamespace(
        keyword_matcher_class=FakeKeywordMatcher,
        semantic_similarity_class=FakeSemanticSimilarity,
        semantic_model="semantic-model",
        settings=SimpleNamespace(semantic=SimpleNamespace(chunk_size=1, overlap=0, batch_size=1)),
    )

    fake_modules = {
        "essay_scoring.models": SimpleNamespace(KeywordMatcherConfig=lambda **kwargs: kwargs),
        "essay_scoring.text_analysis.plagiarism": SimpleNamespace(preprocess_sw=lambda text: [f"sw::{text}"]),
        "essay_scoring.features.pos_score": SimpleNamespace(extract_pos_combinations=lambda text: [["p", text]]),
        "essay_scoring.text_analysis.graph": SimpleNamespace(create_word_vectors=lambda texts: {"texts": texts}),
    }

    monkeypatch.setattr("essay_scoring.scoring.runtime._load_module", lambda module_name: fake_modules[module_name])

    prepared = prepare_reference("Reference Text", runtime=fake_runtime)

    assert prepared.reference_text == "Reference Text"
    assert prepared.reference_embedding == "emb::Reference Text"
    assert prepared.reference_preprocessed_tokens == ("reference", "text")
    assert prepared.reference_sw_tokens == ("sw::Reference Text",)
    assert prepared.reference_pos_combinations == (("p", "Reference Text"),)
    assert prepared.reference_word_vectors == {"texts": ["Reference Text"]}
