"""Tests for keyword matching support and feature exports."""

from __future__ import annotations

import pytest

import essay_scoring.features as feature_exports
import essay_scoring.features.keyword_matcher as keyword_matcher
import essay_scoring.features.keyword_support as keyword_support
from essay_scoring.models import KeywordMatcherConfig


def _clear_keyword_caches() -> None:
    keyword_support.preprocess_text.cache_clear()
    keyword_support.normalize_tokens.cache_clear()
    keyword_support.get_pos_tags.cache_clear()


def test_keyword_feature_exports_match_modules() -> None:
    """Package exports should expose the packaged keyword matcher."""

    assert feature_exports.KeywordMatcher is keyword_matcher.KeywordMatcher
    assert feature_exports.DEFAULT_ALLOWED_POS_TAGS is keyword_matcher.DEFAULT_ALLOWED_POS_TAGS
    assert feature_exports.PUNCTUATION_TABLE is keyword_matcher.PUNCTUATION_TABLE


def test_keyword_support_resolvers_and_stopwords(monkeypatch) -> None:
    """Keyword support helpers should resolve defaults and stopword edge cases."""

    assert keyword_support.resolve_allowed_pos_tags(False, None) is None
    assert keyword_support.resolve_allowed_pos_tags(True, {"NN"}) == {"NN"}
    assert keyword_support.resolve_allowed_pos_tags(True, None) == keyword_support.DEFAULT_ALLOWED_POS_TAGS

    monkeypatch.setattr(keyword_support, "_LEMMA_INIT_FAILED", False)
    assert keyword_support.resolve_lemmatization(False) is False
    assert keyword_support.resolve_lemmatization(True) is True

    monkeypatch.setattr(keyword_support, "_LEMMA_INIT_FAILED", True)
    assert keyword_support.resolve_lemmatization(True) is False

    monkeypatch.setattr(keyword_support.stopwords, "words", lambda language: [])
    stop_words, loaded = keyword_support.load_stop_words(None)
    assert stop_words == set()
    assert loaded is True

    monkeypatch.setattr(
        keyword_support.stopwords,
        "words",
        lambda language: (_ for _ in ()).throw(LookupError("missing")),
    )
    stop_words, loaded = keyword_support.load_stop_words(None)
    assert stop_words == set()
    assert loaded is False

    monkeypatch.setattr(
        keyword_support.stopwords,
        "words",
        lambda language: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    stop_words, loaded = keyword_support.load_stop_words({"custom"})
    assert stop_words == {"custom"}
    assert loaded is False


def test_keyword_support_preprocess_normalize_and_pos_tagging(monkeypatch) -> None:
    """Keyword support helpers should cover nominal and fallback branches."""

    _clear_keyword_caches()
    monkeypatch.setattr(keyword_support, "word_tokenize", lambda text: text.split())
    assert keyword_support.preprocess_text("Hello, the world!", frozenset({"the"})) == ["hello", "world"]
    assert keyword_support.preprocess_text("", frozenset()) == []

    _clear_keyword_caches()
    monkeypatch.setattr(keyword_support, "word_tokenize", lambda text: (_ for _ in ()).throw(LookupError("punkt")))
    assert keyword_support.preprocess_text("Hello", frozenset()) == []

    _clear_keyword_caches()
    monkeypatch.setattr(keyword_support, "word_tokenize", lambda text: (_ for _ in ()).throw(RuntimeError("boom")))
    assert keyword_support.preprocess_text("Hello", frozenset()) == []

    class SuccessLemmatizer:
        @staticmethod
        def lemmatize(token: str) -> str:
            return token.rstrip("s")

    class LookupErrorLemmatizer:
        @staticmethod
        def lemmatize(token: str) -> str:
            raise LookupError(token)

    class ErrorLemmatizer:
        @staticmethod
        def lemmatize(token: str) -> str:
            raise RuntimeError(token)

    _clear_keyword_caches()
    assert keyword_support.normalize_tokens(("cats",), use_lemmatization=False, lemmatizer=None) == ("cats",)
    assert keyword_support.normalize_tokens(
        ("cats", "dogs"),
        use_lemmatization=True,
        lemmatizer=SuccessLemmatizer(),
    ) == ("cat", "dog")
    assert keyword_support.normalize_tokens(
        ("cats",),
        use_lemmatization=True,
        lemmatizer=LookupErrorLemmatizer(),
    ) == ("cats",)
    assert keyword_support.normalize_tokens(
        ("cats",),
        use_lemmatization=True,
        lemmatizer=ErrorLemmatizer(),
    ) == ("cats",)

    _clear_keyword_caches()
    assert keyword_support.get_pos_tags(()) == []
    monkeypatch.setattr(keyword_support, "pos_tag", lambda tokens: [(token, "NN") for token in tokens])
    assert keyword_support.get_pos_tags(("cat",)) == [("cat", "NN")]

    _clear_keyword_caches()
    monkeypatch.setattr(keyword_support, "pos_tag", lambda tokens: (_ for _ in ()).throw(LookupError("tagger")))
    assert keyword_support.get_pos_tags(("cat",)) == []

    _clear_keyword_caches()
    monkeypatch.setattr(keyword_support, "pos_tag", lambda tokens: (_ for _ in ()).throw(RuntimeError("boom")))
    assert keyword_support.get_pos_tags(("cat",)) == []


def test_keyword_matcher_scores_non_pos_paths(monkeypatch) -> None:
    """The matcher should score coverage and cosine similarity without POS tagging."""

    monkeypatch.setattr(keyword_matcher, "load_stop_words", lambda custom_stop_words: ({"the"}, True))
    monkeypatch.setattr(
        keyword_matcher.KeywordMatcher,
        "_preprocess_text",
        staticmethod(lambda text, stop_words: text.lower().split()),
    )
    monkeypatch.setattr(
        keyword_matcher.KeywordMatcher,
        "_normalize_tokens",
        staticmethod(lambda tokens, **kwargs: tuple(token.rstrip("s") for token in tokens)),
    )

    matcher = keyword_matcher.KeywordMatcher(KeywordMatcherConfig(use_pos_tagging=False))
    result = matcher.find_matches_and_score("cats run", "cat run fast")

    assert result.matched_keywords == ["cat", "run"]
    assert result.keywords_matcher_result.keywords_from_a_count == 2
    assert result.keywords_matcher_result.matched_keyword_count == 2
    assert result.keywords_matcher_result.keyword_coverage_score == 1.0
    assert result.keywords_matcher_result.vocabulary_cosine_similarity == pytest.approx(1 / (2**0.5 * 3**0.5))

    empty_result = matcher.find_matches_and_score("", "")
    assert empty_result.matched_keywords == []
    assert empty_result.keywords_matcher_result.keywords_from_a_count == 0
    assert empty_result.keywords_matcher_result.keyword_coverage_score == 0.0

    assert matcher._calculate_keyword_coverage_components({"cat"}, "") == {
        "matched_keywords": [],
        "matched_keyword_count": 0,
        "keyword_coverage_score": 0.0,
    }
    assert matcher._calculate_keyword_coverage_components(set(), "cat run") == {
        "matched_keywords": [],
        "matched_keyword_count": 0,
        "keyword_coverage_score": 0.0,
    }


def test_keyword_matcher_pos_tagging_paths(monkeypatch) -> None:
    """The matcher should cover POS-tagging success and failure branches."""

    monkeypatch.setattr(keyword_matcher, "load_stop_words", lambda custom_stop_words: (set(), True))
    monkeypatch.setattr(
        keyword_matcher.KeywordMatcher,
        "_preprocess_text",
        staticmethod(lambda text, stop_words: text.lower().split()),
    )
    monkeypatch.setattr(
        keyword_matcher.KeywordMatcher,
        "_normalize_tokens",
        staticmethod(lambda tokens, **kwargs: tuple(token.rstrip("s") for token in tokens)),
    )

    matcher = keyword_matcher.KeywordMatcher(KeywordMatcherConfig(use_pos_tagging=True, allowed_pos_tags={"NN"}))
    monkeypatch.setattr(
        keyword_matcher.KeywordMatcher,
        "_get_pos_tags",
        staticmethod(lambda tokens: [("cats", "NN"), ("run", "VB")]),
    )
    assert matcher._extract_keywords_from_a("cats run") == {"cat"}

    matcher.resolved_allowed_pos_tags = None
    assert matcher._extract_keywords_from_a("cats run") == set()

    matcher.resolved_allowed_pos_tags = {"NN"}
    monkeypatch.setattr(keyword_matcher.KeywordMatcher, "_get_pos_tags", staticmethod(lambda tokens: []))
    assert matcher._extract_keywords_from_a("cats run") == set()

    monkeypatch.setattr(
        keyword_matcher.KeywordMatcher,
        "_get_pos_tags",
        staticmethod(lambda tokens: [("cats", "VB")]),
    )
    assert matcher._extract_keywords_from_a("cats run") == set()

    assert matcher._extract_keywords_from_a("") == set()
