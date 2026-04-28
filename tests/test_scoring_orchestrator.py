"""Tests for the scoring orchestrator."""

from __future__ import annotations

from types import SimpleNamespace

from essay_scoring.models import KeywordMatcherScore, MatcherScores, SimilarityMetrics, SinglePairAnalysisResult
from essay_scoring.scoring.orchestrator import score_essay
from essay_scoring.scoring.runtime import ScoringRuntime


class FakeSemanticSimilarity:
    """Fake semantic similarity engine."""

    def __init__(self, **_: object) -> None:
        self.called = True

    def calculate_similarity(self, essay: str, reference: str, metrics_to_calculate: list[str]) -> SimpleNamespace:
        assert essay == "essay"
        assert reference == "reference"
        assert metrics_to_calculate == ["cosine"]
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

        def calculate_similarity(self, essay: str, reference: str, metrics_to_calculate: list[str]) -> SimpleNamespace:
            assert essay == "essay"
            assert reference == "reference"
            assert metrics_to_calculate == ["cosine"]
            return SimpleNamespace(cosine=semantic_cosine)

    def build_input(*, model_answer: str, student_text: str) -> SimpleNamespace:
        return SimpleNamespace(model_answer=model_answer, student_text=student_text)

    def run_text_analysis(payload: SimpleNamespace, *, spacy_nlp_model: object | None = None) -> SinglePairAnalysisResult:
        assert payload.model_answer == "reference"
        assert payload.student_text == "essay"
        assert spacy_nlp_model == "spacy-model"
        return SinglePairAnalysisResult()

    def fake_score_pos(*, model_text: str, candidate_text: str) -> float:
        assert model_text == "reference"
        assert candidate_text == "essay"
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
