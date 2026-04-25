"""Tests for NLP helpers and POS-scoring features."""

from __future__ import annotations

from types import SimpleNamespace

import logging

import pytest

import essay_scoring.features as feature_exports
import essay_scoring.features.pos_score as pos_score
import essay_scoring.nlp as nlp_exports
import essay_scoring.nlp.nltk_setup as nltk_setup
import essay_scoring.nlp.preprocess as preprocess


def test_nlp_exports_match_modules() -> None:
    """Package exports should point at the concrete NLP helpers."""

    assert nlp_exports.eval_based_on_length is preprocess.eval_based_on_length
    assert nlp_exports.ensure_nltk_resources is nltk_setup.ensure_nltk_resources
    assert feature_exports.score_pos is pos_score.score_pos


def test_preprocess_helpers_cover_nominal_and_edge_paths(monkeypatch, capsys) -> None:
    """Preprocessing helpers should handle normal and fallback paths."""

    assert preprocess.eval_based_on_length("a b c", min_length=2) is True
    assert preprocess.eval_based_on_length(123) is False
    assert preprocess.remove_unbalanced_repetition("word word test", top_words_percentage=0.4, frequency_boundary=1.1)
    assert preprocess.remove_unbalanced_repetition("word word", top_words_percentage=5, frequency_boundary=2.0)
    assert preprocess.remove_unbalanced_repetition("", frequency_boundary=0.9) is False
    assert preprocess.eval_based_on_repetition("a b c", percentage_threshold=0.6) is True
    assert preprocess.eval_based_on_repetition("a a a", percentage_threshold=0.6) is False
    assert preprocess.eval_based_on_repetition("   ", percentage_threshold=0.6) is True
    assert preprocess.eval_based_on_repetition(None) is False
    assert preprocess.remove_punctuation("Hello, world!") == "Hello world"
    assert preprocess.remove_punctuation(None) == ""
    assert preprocess.is_answer_exact_match_to_question("a", "b") is True
    assert preprocess.is_answer_exact_match_to_question("a", "a") is False
    assert preprocess.get_first_unique_word_sequence("one two two three") == "one two"
    assert preprocess.get_first_unique_word_sequence(None) == ""
    assert preprocess.check_for_repeating_sequences("Go go. Go go.") is True
    assert preprocess.check_for_repeating_sequences("") is False
    assert preprocess.check_for_repeating_sequences(None) is False
    assert preprocess.remove_question_from_answer_ends("question answer question", "question") == " answer "
    assert preprocess.remove_question_from_answer_ends("answer", "question") == "answer"
    assert preprocess.remove_question_from_answer_ends(7, "question") == 7

    with pytest.raises(TypeError):
        preprocess.get_unique_words_from_string(7)

    monkeypatch.setattr(preprocess, "nltk_stopwords", None)
    monkeypatch.setattr(preprocess, "word_tokenize", None)
    assert preprocess.get_unique_words_from_string("Anything here") == set()
    assert "Cannot extract unique words" in capsys.readouterr().out

    class FakeStopWords:
        @staticmethod
        def words(language: str) -> list[str]:
            assert language == "english"
            return ["the"]

    monkeypatch.setattr(preprocess, "nltk_stopwords", FakeStopWords())
    monkeypatch.setattr(preprocess, "word_tokenize", lambda text: text.split())
    assert preprocess.get_unique_words_from_string("The quick brown fox") == {"quick", "brown", "fox"}

    class AttributeErrorStopWords:
        @staticmethod
        def words(language: str) -> list[str]:
            raise AttributeError("missing")

    monkeypatch.setattr(preprocess, "nltk_stopwords", AttributeErrorStopWords())
    assert preprocess.get_unique_words_from_string("Alpha beta") == {"alpha", "beta"}

    class LookupErrorStopWords:
        @staticmethod
        def words(language: str) -> list[str]:
            raise LookupError("missing")

    monkeypatch.setattr(preprocess, "nltk_stopwords", LookupErrorStopWords())
    assert preprocess.get_unique_words_from_string("Alpha beta") == {"alpha", "beta"}
    assert "Proceeding without stopword filtering" in capsys.readouterr().out

    assert preprocess.contains_sufficient_grammatical_structure({"a": "AUX"}) is True
    assert preprocess.contains_sufficient_grammatical_structure({"a": "NOUN"}) is False
    assert "DEBUG: Unique POS tags in sentence:" in capsys.readouterr().out


def test_nltk_resource_setup_downloads_missing_items(monkeypatch) -> None:
    """The NLTK resource helper should download only missing resources."""

    seen_paths: list[str] = []
    downloaded: list[str] = []
    missing = {nltk_setup.REQUIRED_RESOURCES[1][1]}

    def fake_find(path: str) -> None:
        seen_paths.append(path)
        if path in missing:
            raise LookupError(path)

    monkeypatch.setattr(nltk_setup.nltk.data, "find", fake_find)
    monkeypatch.setattr(nltk_setup.nltk, "download", lambda resource, quiet=True: downloaded.append(resource))

    nltk_setup.ensure_nltk_resources()

    assert seen_paths == [path for _, path in nltk_setup.REQUIRED_RESOURCES]
    assert downloaded == [nltk_setup.REQUIRED_RESOURCES[1][0]]


def test_pos_feature_helpers_cover_core_paths(monkeypatch, caplog) -> None:
    """POS feature helpers should handle happy-path, fallback, and error scenarios."""

    class FakeToken:
        def __init__(self, text: str, pos_: str) -> None:
            self.text = text
            self.pos_ = pos_

    class FakeVector:
        def __init__(self, text: str) -> None:
            self.text = text

        def similarity(self, other: "FakeVector") -> float:
            if self.text == "boom" or other.text == "boom":
                raise RuntimeError("bad vector")
            return 1.0 if self.text[0] == other.text[0] else 0.0

    def fake_nlp(sentence: str):
        if sentence == "raises":
            raise RuntimeError("bad nlp")
        mapping = {
            "john runs": [FakeToken("john", "PROPN"), FakeToken("runs", "VERB")],
            "john apple": [FakeToken("john", "PROPN"), FakeToken("apple", "NOUN")],
            "john runs apple": [FakeToken("john", "PROPN"), FakeToken("runs", "VERB"), FakeToken("apple", "NOUN")],
        }
        if sentence in mapping:
            return mapping[sentence]
        return FakeVector(sentence)

    monkeypatch.setattr(pos_score, "nlp", None)
    with caplog.at_level(logging.WARNING):
        assert pos_score.extract_pos_combinations("Any text") == []
    assert "SpaCy model ('nlp') not available" in caplog.text
    caplog.clear()

    monkeypatch.setattr(pos_score, "nlp", fake_nlp)
    monkeypatch.setattr(pos_score.nltk, "sent_tokenize", lambda text: ["john runs", "john apple", "john runs apple"])
    assert pos_score.extract_pos_combinations("Mixed text") == [
        ["john", "runs"],
        ["john", "apple"],
        ["john", "runs", "apple"],
    ]

    monkeypatch.setattr(pos_score.nltk, "sent_tokenize", lambda text: (_ for _ in ()).throw(RuntimeError("bad split")))
    with caplog.at_level(logging.WARNING):
        assert pos_score.extract_pos_combinations("john runs. john apple") == [["john", "runs"], ["john", "apple"]]
    assert "Falling back to splitting by periods" in caplog.text
    caplog.clear()

    monkeypatch.setattr(pos_score, "nlp", fake_nlp)
    assert pos_score.pos_combinations(["john runs", "john apple", "john runs apple"]) == [
        ["john", "runs"],
        ["john", "apple"],
        ["john", "runs", "apple"],
    ]
    assert pos_score.match_triplet(("john", "run", "apple"), ("john", "run", "apple")) is True
    assert pos_score.match_triplet(("john", "run", "apple"), ("john", "rest", "ant")) is True
    assert pos_score.match_triplet(("john", "boom", "apple"), ("john", "rest", "ant")) is False
    assert pos_score.match_duplet("john", "run", "john", "run") is True
    assert pos_score.match_duplet("john", "run", "john", "rest") is True
    assert pos_score.match_duplet("john", "boom", "john", "rest") is False

    assert pos_score.calculate_pos_overlap([], [["john", "runs"]]) == 0.0

    monkeypatch.setattr(pos_score, "_match_triplet_with_logging", lambda *args: True)
    monkeypatch.setattr(pos_score, "_match_duplet_with_logging", lambda *args: True)
    assert pos_score.calculate_pos_overlap([["john", "runs"], ["john", "runs", "apple"]], [["a", "b"], ["a", "b", "c"]]) == 1.0

    monkeypatch.setattr(pos_score, "extract_pos_combinations", lambda text: [["john", "runs"]] if text == "model" else [["john", "runs"]])
    monkeypatch.setattr(pos_score, "calculate_pos_overlap", lambda model, candidate: 0.5)
    with caplog.at_level(logging.INFO):
        assert pos_score.score_pos("model", "candidate") == 0.5
    assert "Extracting POS combinations..." in caplog.text
    assert "Calculating POS overlap and logging each comparison..." in caplog.text
    assert "POS score computed in" in caplog.text


def test_pos_internal_logging_helpers(monkeypatch, caplog) -> None:
    """Internal logging helpers should report similarities and handle exceptions."""

    class FakeVector:
        def __init__(self, text: str) -> None:
            self.text = text

        def similarity(self, other: "FakeVector") -> float:
            if self.text == "boom" or other.text == "boom":
                raise RuntimeError("bad vector")
            return 0.9

    calls: list[str] = []

    def fake_nlp(text: str) -> FakeVector:
        calls.append(text)
        return FakeVector(text)

    monkeypatch.setattr(pos_score, "nlp", fake_nlp)

    with caplog.at_level(logging.DEBUG):
        assert pos_score._match_triplet_with_logging(["john", "run", "apple"], ["john", "run", "apple"], 0, 0) is True
        assert pos_score._match_duplet_with_logging(["john", "run"], ["john", "run"], 0, 1) is True
        assert pos_score._match_triplet_with_logging(["john", "run", "apple"], ["john", "rest", "ant"], 1, 2) is True
        assert pos_score._match_duplet_with_logging(["john", "run"], ["john", "rest"], 3, 4) is True
    assert "exact match" in caplog.text
    assert "[Triplet] Model combo 1 vs Cand combo 2" in caplog.text
    assert "[Duplet] Model combo 3 vs Cand combo 4" in caplog.text
    assert calls == ["run", "rest", "apple", "ant", "run", "rest"]

    assert pos_score._match_triplet_with_logging(["john", "boom", "apple"], ["john", "rest", "ant"], 5, 6) is False
    assert pos_score._match_duplet_with_logging(["john", "boom"], ["john", "rest"], 7, 8) is False

    monkeypatch.setattr(pos_score, "nlp", None)
    assert pos_score._calculate_similarity("run", "rest") is None
