"""Tests for the scoring orchestrator."""

from __future__ import annotations

from types import SimpleNamespace

from essay_scoring.models import KeywordMatcherScore, MatcherScores, SimilarityMetrics, SinglePairAnalysisResult
from essay_scoring.scoring.orchestrator import score_essay
from essay_scoring.scoring.runtime import PreparedReference, ScoringRuntime


class FakeSemanticSimilarity:
    """Fake semantic similarity engine."""

    def __init__(self, **_: object) -> None:
        self.called = True

    def calculate_similarity(
        self,
        essay: str,
        reference: str,
        metrics_to_calculate: list[str],
        *,
        precomputed_emb2: object | None = None,
    ) -> SimpleNamespace:
        assert essay == "essay"
        assert reference == "reference"
        assert metrics_to_calculate == ["cosine"]
        assert precomputed_emb2 is None
        return SimpleNamespace(cosine=0.75)


class FakeSimilarityCalculator:
    """Fake general similarity calculator."""

    def __init__(self, config: object) -> None:
        self.config = config

    def calculate_single_pair(self, reference: str, essay: str) -> SimilarityMetrics:
        assert reference == "reference"
        assert essay == "essay"
        return SimilarityMetrics(ratio=0.9)


class FakeKeywordMatcher:
    """Fake keyword matcher implementation."""

    def __init__(self, config: object) -> None:
        self.config = config
        self.stop_words = {"and"}

    @staticmethod
    def _preprocess_text(text: str, stop_words: frozenset[str]) -> list[str]:
        return [token for token in text.lower().split() if token not in stop_words]

    @staticmethod
    def _calculate_vocab_cosine_from_tokens(tokens_a: tuple[str, ...], tokens_b: tuple[str, ...]) -> float:
        return 0.5 if tokens_a and tokens_b else 0.0

    @staticmethod
    def _extract_keywords_from_tokens(tokens_a: tuple[str, ...]) -> set[str]:
        return set(tokens_a)

    @staticmethod
    def _calculate_keyword_coverage_components_from_tokens(keywords_a_set: set[str], tokens_b: tuple[str, ...]) -> dict[str, object]:
        matched = sorted(keywords_a_set.intersection(set(tokens_b)))
        return {
            "matched_keywords": matched,
            "matched_keyword_count": len(matched),
            "keyword_coverage_score": (len(matched) / len(keywords_a_set)) if keywords_a_set else 0.0,
        }

    def find_matches_and_score(self, paragraph_a: str, paragraph_b: str) -> MatcherScores:
        assert paragraph_a == "reference"
        assert paragraph_b == "essay"
        return MatcherScores(
            matched_keywords=["alpha"],
            keywords_matcher_result=KeywordMatcherScore(
                keywords_from_a_count=1,
                matched_keyword_count=1,
                keyword_coverage_score=1.0,
                vocabulary_cosine_similarity=0.5,
            ),
        )


class FakeAmrCalculator:
    """Fake AMR calculator."""

    def calculate_amr_features(self, reference: str, essay: str) -> dict[str, float]:
        assert reference == "reference"
        assert essay == "essay"
        return {
            "smatch_fscore": 0.1,
            "smatch_precision": 0.2,
            "smatch_recall": 0.3,
            "concept_jaccard": 0.4,
            "named_entity_jaccard": 0.5,
            "negation_jaccard": 0.6,
            "root_similarity": 0.7,
        }


def build_runtime(
    *,
    semantic_cosine: float | None,
    amr_calculator: object | None,
) -> ScoringRuntime:
    """Build a fake runtime for orchestrator tests."""

    class SemanticSimilarity:
        def __init__(self, **_: object) -> None:
            self.called = True

        def _calculate_similarity_impl(
            self,
            essay: str,
            reference: str,
            metrics_to_calculate: list[str],
            *,
            precomputed_emb2: object | None,
        ) -> SimpleNamespace:
            assert essay == "essay"
            assert reference == "reference"
            assert metrics_to_calculate == ["cosine"]
            assert precomputed_emb2 in (None, "cached-emb")
            return SimpleNamespace(cosine=semantic_cosine)

        def calculate_similarity(
            self,
            essay: str,
            reference: str,
            metrics_to_calculate: list[str],
            *,
            precomputed_emb2: object | None = None,
        ) -> SimpleNamespace:
            return self._calculate_similarity_impl(
                essay,
                reference,
                metrics_to_calculate,
                precomputed_emb2=precomputed_emb2,
            )

    def build_input(*, model_answer: str, student_text: str) -> SimpleNamespace:
        return SimpleNamespace(model_answer=model_answer, student_text=student_text)

    def run_text_analysis(
        payload: SimpleNamespace,
        *,
        spacy_nlp_model: object | None = None,
        preprocessed_student_sw_tokens: tuple[str, ...] | None = None,
        preprocessed_model_sw_tokens: tuple[str, ...] | None = None,
    ) -> SinglePairAnalysisResult:
        assert payload.model_answer == "reference"
        assert payload.student_text == "essay"
        assert spacy_nlp_model == "spacy-model"
        assert preprocessed_student_sw_tokens is not None
        assert preprocessed_model_sw_tokens in (None, ("model", "tokens"))
        return SinglePairAnalysisResult()

    def fake_score_pos(
        *,
        model_text: str,
        candidate_text: str,
        precomputed_model_combinations: tuple[tuple[str, ...], ...] | None = None,
    ) -> float:
        assert model_text == "reference"
        assert candidate_text == "essay"
        assert precomputed_model_combinations in (None, (("combo",),))
        return 0.25

    return ScoringRuntime(
        amr_calculator=amr_calculator,
        keyword_matcher_class=FakeKeywordMatcher,
        score_pos=fake_score_pos,
        semantic_model=object(),
        semantic_similarity_class=SemanticSimilarity,
        settings=SimpleNamespace(semantic=SimpleNamespace(chunk_size=1, overlap=2, batch_size=3)),
        similarity_calculator_class=FakeSimilarityCalculator,
        similarity_config=object(),
        spacy_model="spacy-model",
        single_pair_analysis_input_class=build_input,
        run_single_pair_text_analysis=run_text_analysis,
    )


def test_score_essay_returns_full_scores_when_amr_available() -> None:
    """The orchestrator should assemble the full score object when AMR is enabled."""

    result = score_essay(
        essay="essay",
        reference="reference",
        runtime=build_runtime(semantic_cosine=0.75, amr_calculator=FakeAmrCalculator()),
    )

    assert result.semantic_score == 0.75
    assert result.similarity_metrics.ratio == 0.9
    assert result.keyword_matcher.keyword_coverage_score == 1.0
    assert result.pos_score == 0.25
    assert result.amr_scores is not None
    assert result.amr_scores.root_similarity == 0.7


def test_score_essay_logs_warning_and_skips_amr_when_unavailable(caplog) -> None:
    """The orchestrator should warn when semantic similarity is missing and skip absent AMR runtime."""

    with caplog.at_level("WARNING"):
        result = score_essay(
            essay="essay",
            reference="reference",
            runtime=build_runtime(semantic_cosine=None, amr_calculator=None),
        )

    assert result.semantic_score is None
    assert result.amr_scores is None
    assert "Semantic cosine similarity calculation failed" in caplog.text


def test_score_essay_accepts_prepared_reference() -> None:
    """The orchestrator should accept PreparedReference and use its reference_text."""

    prepared = PreparedReference(
        reference_text="reference",
        reference_embedding="cached-emb",
        reference_preprocessed_tokens=(),
        reference_sw_tokens=("model", "tokens"),
        reference_pos_combinations=(("combo",),),
        reference_word_vectors=None,
    )

    result = score_essay(
        essay="essay",
        reference=prepared,
        runtime=build_runtime(semantic_cosine=0.75, amr_calculator=FakeAmrCalculator()),
    )

    assert result.semantic_score == 0.75
    assert result.similarity_metrics.ratio == 0.9
