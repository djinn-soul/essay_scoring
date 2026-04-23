"""Tests for the packaged AMR similarity module."""

from __future__ import annotations
from types import SimpleNamespace

import penman
import pytest

import essay_scoring.amr as amr_package
import essay_scoring.amr.calculator as amr_calculator_module
import essay_scoring.amr.example as amr_example
import essay_scoring.amr.extractors as amr_extractors
import essay_scoring.bootstrap as bootstrap_package


def test_amr_exports_and_constants() -> None:
    """The AMR package should expose the packaged entrypoints and defaults."""

    assert amr_package.AMRSimilarityCalculator is amr_calculator_module.AMRSimilarityCalculator
    assert amr_package.parse_amr is amr_extractors.parse_amr
    assert amr_package.NEGATION_PLACEHOLDER == "HAS_NEGATION"
    assert amr_package.MAX_TEXT_SAMPLE_LENGTH == 100
    assert amr_package.build_empty_amr_results()["smatch_fscore"] is None
    assert "root_similarity" in amr_package.AMR_RESULT_KEYS


def test_parse_amr_paths() -> None:
    """AMR parsing should handle missing models, empty inputs, and parser outcomes."""

    class GoodStoG:
        @staticmethod
        def parse_sents(
            sentences: list[str],
            *,
            add_metadata: bool = True,
            disable_progress: bool = False,
        ) -> list[str]:
            assert add_metadata is False
            assert disable_progress is True
            return ["(a / alpha)"]

    class EmptyStoG:
        @staticmethod
        def parse_sents(
            sentences: list[str],
            *,
            add_metadata: bool = True,
            disable_progress: bool = False,
        ) -> list[object]:
            return [None]

    class ErrorStoG:
        @staticmethod
        def parse_sents(
            sentences: list[str],
            *,
            add_metadata: bool = True,
            disable_progress: bool = False,
        ) -> list[str]:
            raise RuntimeError("boom")

    assert amr_extractors.parse_amr(None, "hello") is None
    assert amr_extractors.parse_amr(GoodStoG(), "") is None
    assert amr_extractors.parse_amr(GoodStoG(), "...") is None
    assert amr_extractors.parse_amr(GoodStoG(), "Hello. World.") == "(a / alpha)"
    assert amr_extractors.parse_amr(EmptyStoG(), "Hello") is None
    assert amr_extractors.parse_amr(ErrorStoG(), "Hello") is None


def test_extractors_cover_success_and_failures(monkeypatch) -> None:
    """Extractor helpers should cover success, decode failures, and fallback paths."""

    class FakeGraph:
        top = "root"

        @staticmethod
        def variables() -> set[str]:
            return {"root", "existing"}

        @staticmethod
        def instances() -> list[tuple[str, str, object]]:
            return [("root", "want-01", None), ("x", "person", None)]

        @staticmethod
        def edges() -> list[tuple[str, str, str]]:
            return [
                ("x", ":wiki", '"Alice"'),
                ("x", ":name", '"Bob"'),
                ("x", ":arg0", "existing"),
                ("x", ":mod", '"blue"'),
            ]

        @staticmethod
        def attributes() -> list[tuple[str, str, str]]:
            return [
                ("x", ":wiki", '"Wonderland"'),
                ("x", ":name", '"Carol"'),
                ("x", ":value", "5"),
                ("x", ":wiki", "-"),
                ("x", ":attr", "existing"),
            ]

    assert amr_extractors.get_graph_concepts("") == set()
    assert amr_extractors.get_named_entities("") == set()
    assert amr_extractors.get_negations("") == set()
    assert amr_extractors.get_root_concept("") is None

    monkeypatch.setattr(amr_extractors.penman, "decode", lambda graph: FakeGraph())
    assert amr_extractors.get_graph_concepts("(x / person)") == {"want-01", "person", "blue", "Wonderland", "Carol", "5", "Alice", "Bob", "-"}
    assert amr_extractors.get_named_entities("(x / person)") == {"Wonderland", "Alice", "Bob", "Carol"}
    assert amr_extractors.get_negations("(x / person :polarity -)") == {amr_package.NEGATION_PLACEHOLDER}
    assert amr_extractors.get_negations("(x / person)") == set()
    assert amr_extractors.get_root_concept("(x / person)") == "want-01"

    class GraphWithNoTop(FakeGraph):
        top = None

    monkeypatch.setattr(amr_extractors.penman, "decode", lambda graph: GraphWithNoTop())
    assert amr_extractors.get_root_concept("(x / person)") is None

    class GraphWithoutRoot(FakeGraph):
        top = "missing"

    monkeypatch.setattr(amr_extractors.penman, "decode", lambda graph: GraphWithoutRoot())
    assert amr_extractors.get_root_concept("(x / person)") is None

    monkeypatch.setattr(amr_extractors.penman, "decode", lambda graph: (_ for _ in ()).throw(penman.DecodeError("boom")))
    assert amr_extractors.get_graph_concepts("(x / person)") == set()
    assert amr_extractors.get_named_entities("(x / person)") == set()
    assert amr_extractors.get_root_concept("(x / person)") is None

    monkeypatch.setattr(amr_extractors.penman, "decode", lambda graph: (_ for _ in ()).throw(RuntimeError("boom")))
    assert amr_extractors.get_graph_concepts("(x / person)") == set()
    assert amr_extractors.get_named_entities("(x / person)") == set()
    assert amr_extractors.get_root_concept("(x / person)") is None


def test_calculator_and_example_paths(monkeypatch, capsys) -> None:
    """Calculator and example helpers should cover success, failures, and fallbacks."""

    with pytest.raises(ValueError):
        amr_calculator_module.AMRSimilarityCalculator(None)  # type: ignore[arg-type]

    calculator = amr_calculator_module.AMRSimilarityCalculator(stog_model=SimpleNamespace())
    calculator.stog_model = None
    assert calculator.calculate_amr_features("a", "b") == amr_package.build_empty_amr_results()
    calculator.stog_model = SimpleNamespace()

    monkeypatch.setattr(amr_calculator_module, "parse_amr", lambda stog_model, text: None)
    assert calculator.calculate_amr_features("a", "b") == amr_package.build_empty_amr_results()

    monkeypatch.setattr(amr_calculator_module, "parse_amr", lambda stog_model, text: text)
    monkeypatch.setattr(amr_calculator_module, "_compute_smatch_serial", lambda left, right: (0.1, 0.2, 0.3))
    monkeypatch.setattr(amr_calculator_module, "get_graph_concepts", lambda graph: {"shared", graph})
    monkeypatch.setattr(amr_calculator_module, "get_named_entities", lambda graph: {"entity"} if graph == "left" else {"entity", "other"})
    monkeypatch.setattr(
        amr_calculator_module,
        "get_negations",
        lambda graph: {amr_package.NEGATION_PLACEHOLDER} if graph == "left" else set(),
    )
    monkeypatch.setattr(amr_calculator_module, "get_root_concept", lambda graph: "root" if graph in {"left", "right"} else None)

    success = calculator.calculate_amr_features("left", "right")
    assert success["smatch_fscore"] == 0.3
    assert success["smatch_precision"] == 0.1
    assert success["smatch_recall"] == 0.2
    assert success["concept_jaccard"] == pytest.approx(1 / 3)
    assert success["named_entity_jaccard"] == 0.5
    assert success["negation_jaccard"] == 0.0
    assert success["root_similarity"] == 1.0

    smatch_failure = amr_package.build_empty_amr_results()
    monkeypatch.setattr(
        amr_calculator_module,
        "_compute_smatch_serial",
        lambda left, right: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    calculator._calculate_smatch("left", "right", smatch_failure)
    assert smatch_failure["smatch_fscore"] is None

    jaccard_empty = amr_package.build_empty_amr_results()
    calculator._calculate_jaccard(jaccard_empty, "concept_jaccard", "left", "right", lambda graph: set(), "Concept")
    assert jaccard_empty["concept_jaccard"] == 1.0

    jaccard_failure = amr_package.build_empty_amr_results()
    calculator._calculate_jaccard(
        jaccard_failure,
        "concept_jaccard",
        "left",
        "right",
        lambda graph: (_ for _ in ()).throw(RuntimeError("boom")),
        "Concept",
    )
    assert jaccard_failure["concept_jaccard"] is None

    negation_match = amr_package.build_empty_amr_results()
    monkeypatch.setattr(amr_calculator_module, "get_negations", lambda graph: set())
    calculator._calculate_negation_overlap("left", "right", negation_match)
    assert negation_match["negation_jaccard"] == 1.0

    negation_failure = amr_package.build_empty_amr_results()
    monkeypatch.setattr(amr_calculator_module, "get_negations", lambda graph: (_ for _ in ()).throw(RuntimeError("boom")))
    calculator._calculate_negation_overlap("left", "right", negation_failure)
    assert negation_failure["negation_jaccard"] is None

    root_mismatch = amr_package.build_empty_amr_results()
    monkeypatch.setattr(amr_calculator_module, "get_root_concept", lambda graph: "left-root" if graph == "left" else "right-root")
    calculator._calculate_root_similarity("left", "right", root_mismatch)
    assert root_mismatch["root_similarity"] == 0.0

    root_failure = amr_package.build_empty_amr_results()
    monkeypatch.setattr(amr_calculator_module, "get_root_concept", lambda graph: (_ for _ in ()).throw(RuntimeError("boom")))
    calculator._calculate_root_similarity("left", "right", root_failure)
    assert root_failure["root_similarity"] is None

    noisy = amr_package.build_empty_amr_results()

    def noisy_smatch(left, right):
        print("smatch-noise")
        return 0.4, 0.5, 0.6

    monkeypatch.setattr(amr_calculator_module, "_compute_smatch_serial", noisy_smatch)
    calculator._calculate_smatch("left", "right", noisy)
    assert noisy["smatch_fscore"] == 0.6
    assert "smatch-noise" not in capsys.readouterr().out


def test_compute_smatch_serial_uses_match_pair(monkeypatch) -> None:
    """The serial smatch helper should aggregate match counts without multiprocessing."""

    observed_pairs: list[tuple[str, str]] = []

    def fake_match_pair(pair: tuple[str, str]) -> tuple[int, int, int]:
        observed_pairs.append(pair)
        return 1, 2, 3

    monkeypatch.setattr(amr_calculator_module.smatch_enhanced, "match_pair", fake_match_pair)
    monkeypatch.setattr(amr_calculator_module.smatch_enhanced.smatch, "compute_f", lambda match, test, gold: (match, test, gold))
    assert amr_calculator_module._compute_smatch_serial(["left"], ["right"]) == (1, 2, 3)
    assert observed_pairs == [("left", "right")]


def test_amr_example_resolution_paths(monkeypatch, capsys) -> None:
    """AMR example helpers should still resolve calculators and print expected status text."""

    provided = SimpleNamespace()
    assert amr_example._resolve_amr_calculator(provided) is provided

    monkeypatch.setattr(bootstrap_package, "runtime", SimpleNamespace(amr_calculator="runtime-calculator"), raising=False)
    assert amr_example._resolve_amr_calculator() == "runtime-calculator"

    monkeypatch.setattr(amr_example, "_resolve_amr_calculator", lambda default=None: None)
    assert amr_example.run_amr_similarity_example() == []
    assert "skipped" in capsys.readouterr().out

    class FakeCalculator:
        @staticmethod
        def calculate_amr_features(text1: str, text2: str) -> dict[str, float]:
            return {"root_similarity": 1.0}

    monkeypatch.setattr(amr_example, "_resolve_amr_calculator", lambda default=None: FakeCalculator())
    example_results = amr_example.run_amr_similarity_example()
    assert len(example_results) == len(amr_example.EXAMPLE_TEXT_PAIRS)
    assert example_results[0]["scores"] == {"root_similarity": 1.0}
    assert "completed" in capsys.readouterr().out


def test_smatch_log_redirect_helpers() -> None:
    """Low-level AMR/smatch log globals should be restorable after redirection."""

    original = (amr_calculator_module.amr.ERROR_LOG, amr_calculator_module.amr.DEBUG_LOG)
    buffer = amr_calculator_module.io.StringIO()
    previous = amr_calculator_module._set_smatch_logs(buffer)
    assert amr_calculator_module.amr.ERROR_LOG is buffer
    assert amr_calculator_module.smatch.ERROR_LOG is buffer
    amr_calculator_module._restore_smatch_logs(previous)
    assert (amr_calculator_module.amr.ERROR_LOG, amr_calculator_module.amr.DEBUG_LOG) == original
