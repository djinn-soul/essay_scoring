"""Tests for packaged config and bootstrap modules."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def test_config_loader_helpers_and_settings(monkeypatch, tmp_path, caplog) -> None:
    """Config helpers should load files and build settings objects predictably."""

    from essay_scoring.config import loader, schema

    dev_env_path = tmp_path / "dev.env"
    dev_env_path.write_text("APP__NAME=FromEnv\n", encoding="utf-8")
    envs_dir = tmp_path / "envs"
    envs_dir.mkdir()
    (envs_dir / "dev.yaml").write_text(yaml.safe_dump({"app": {"name": "FromYaml"}}), encoding="utf-8")
    (envs_dir / "prod.yaml").write_text(yaml.safe_dump(["not-a-dict"]), encoding="utf-8")

    loader._load_env_file("dev", tmp_path)
    assert dev_env_path.exists()
    assert loader._load_yaml_config("dev", tmp_path)["app"]["name"] == "FromYaml"
    assert loader._load_yaml_config("prod", tmp_path) == {}
    assert loader._load_yaml_config("stage", tmp_path) == {}

    valid_settings = schema.Settings(env="dev")
    with pytest.raises(ValueError):
        schema.Settings(env="bad")

    with caplog.at_level(logging.INFO):
        loader._validate_and_log_env_settings(valid_settings, "dev", {})
        loader._validate_and_log_env_settings(SimpleNamespace(env="prod"), "dev", {})
        loader._validate_and_log_env_settings(SimpleNamespace(env="prod"), "dev", {"env": "prod"})

    loader.get_settings.cache_clear()
    monkeypatch.setenv("APP_ENV", "qa")
    monkeypatch.setattr(loader, "_load_env_file", lambda effective_env, project_root: None)
    monkeypatch.setattr(loader, "_load_yaml_config", lambda effective_env, project_root: {"app": {"name": "Loaded"}})
    settings = loader.get_settings()
    loader.get_settings.cache_clear()

    assert settings.env == "dev"
    assert settings.app.name == "Loaded"

    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setattr(loader, "_load_yaml_config", lambda effective_env, project_root: {"env": "prod"})
    settings = loader.get_settings()
    loader.get_settings.cache_clear()
    assert settings.env == "prod"


def test_amr_model_path_resolution_handles_local_relative_and_docker_paths(tmp_path) -> None:
    """AMR model paths should resolve to the local project path in both local and Docker-style configs."""

    from essay_scoring.config import loader

    project_root = tmp_path
    model_dir = project_root / "models" / "amr" / "model_parse_xfm_bart_base-v0_1_0"
    model_dir.mkdir(parents=True)

    relative_path = loader._resolve_amr_model_path("./models/amr/model_parse_xfm_bart_base-v0_1_0", project_root)
    docker_style_path = loader._resolve_amr_model_path("/app/models/amr/model_parse_xfm_bart_base-v0_1_0", project_root)
    normalized_config = loader._normalize_file_config(
        {"amr": {"enabled": True, "model_path": "/app/models/amr/model_parse_xfm_bart_base-v0_1_0"}},
        project_root,
    )

    assert relative_path == str(model_dir.resolve())
    assert docker_style_path == str(model_dir.resolve())
    assert normalized_config["amr"]["model_path"] == str(model_dir.resolve())


def test_amr_model_path_resolution_handles_empty_and_non_docker_absolute_paths(tmp_path) -> None:
    """AMR path normalization should leave empty and unrelated absolute paths predictable."""

    from essay_scoring.config import loader

    project_root = tmp_path
    missing_absolute_path = str((project_root / "external" / "missing-model").resolve())

    assert loader._resolve_amr_model_path("", project_root) == ""
    assert loader._resolve_amr_model_path(missing_absolute_path, project_root) == missing_absolute_path
    assert loader._normalize_file_config({"amr": {"model_path": missing_absolute_path}}, project_root)["amr"][
        "model_path"
    ] == missing_absolute_path
    assert loader._normalize_file_config({"amr": {"enabled": True}}, project_root) == {"amr": {"enabled": True}}
    assert loader._normalize_file_config({"amr": "invalid"}, project_root) == {"amr": "invalid"}


def test_amr_model_path_resolution_covers_missing_candidates_and_existing_absolute_paths(tmp_path) -> None:
    """AMR path resolution should be deterministic for missing candidates and existing absolute paths."""

    from essay_scoring.config import loader

    project_root = tmp_path
    missing_docker_path = loader._resolve_amr_model_path("/app/models/amr/missing-model", project_root)
    missing_relative_path = loader._resolve_amr_model_path("./models/amr/missing-model", project_root)
    existing_absolute_dir = project_root / "absolute-model"
    existing_absolute_dir.mkdir()
    existing_absolute_path = loader._resolve_amr_model_path(str(existing_absolute_dir), project_root)

    assert missing_docker_path == str((project_root / "models" / "amr" / "missing-model").resolve())
    assert missing_relative_path == str((project_root / "models" / "amr" / "missing-model").resolve())
    assert existing_absolute_path == str(existing_absolute_dir.resolve())


def test_config_runtime_handles_spacy_load_outcomes(monkeypatch) -> None:
    """Config runtime should handle success and failure while loading spaCy."""

    import essay_scoring.config.loader as loader_module
    import spacy

    monkeypatch.setattr(
        loader_module,
        "get_settings",
        lambda: SimpleNamespace(spacy_config=SimpleNamespace(model_name="fake-spacy-model")),
    )
    monkeypatch.setattr(spacy, "load", lambda model_name: {"model_name": model_name})
    runtime_module = importlib.import_module("essay_scoring.config.runtime")
    runtime_module = importlib.reload(runtime_module)
    assert runtime_module.spacy_model == {"model_name": "fake-spacy-model"}

    monkeypatch.setattr(spacy, "load", lambda model_name: (_ for _ in ()).throw(OSError(model_name)))
    runtime_module = importlib.reload(runtime_module)
    assert runtime_module.spacy_model is None

    monkeypatch.setattr(spacy, "load", lambda model_name: (_ for _ in ()).throw(RuntimeError(model_name)))
    runtime_module = importlib.reload(runtime_module)
    assert runtime_module.spacy_model is None


def test_logging_utils_basic_and_rich_paths(monkeypatch) -> None:
    """Logging bootstrap should support both standard and rich setups."""

    import essay_scoring.bootstrap.logging_utils as logging_utils

    monkeypatch.setattr(logging_utils, "_rich_available", False)
    monkeypatch.setattr(logging_utils, "RichHandler", None)
    monkeypatch.setattr(logging_utils, "Console", None)
    logging_utils.setup_global_logger(app_name="BasicApp", force_basic_logging=False)
    assert callable(logging_utils.get_separator_func())

    class FakeConsole:
        def __init__(self, stderr: bool = False) -> None:
            self.stderr = stderr
            self.print_calls: list[tuple[str, str]] = []

        def print(self, text: str, style: str = "") -> None:
            self.print_calls.append((text, style))

    class FakeRichHandler(logging.Handler):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(level=kwargs.get("level", logging.INFO))

        def emit(self, record: logging.LogRecord) -> None:
            self.record = record

    monkeypatch.setattr(logging_utils, "_rich_available", True)
    monkeypatch.setattr(logging_utils, "Console", FakeConsole)
    monkeypatch.setattr(logging_utils, "RichHandler", FakeRichHandler)
    logging_utils.setup_global_logger(app_name="RichApp", force_basic_logging=False)
    assert callable(logging_utils.get_separator_func())
    logging.basicConfig(level=logging.INFO, force=True)


def test_bootstrap_runtime_success_and_missing_amr(monkeypatch) -> None:
    """Bootstrap runtime should initialize semantic state and tolerate missing AMR paths."""

    import essay_scoring.bootstrap.logging_utils as logging_utils
    import essay_scoring.amr as amr_package
    import essay_scoring.config as config_package
    import amrlib
    import sentence_transformers

    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    monkeypatch.setattr(logging_utils, "setup_global_logger", lambda **kwargs: None)
    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        lambda model_name, device=None: {"model_name": model_name, "device": device},
    )

    config_package.settings = SimpleNamespace(
        app=SimpleNamespace(name="TestApp", log_level="INFO"),
        env="dev",
        semantic=SimpleNamespace(model_name="mini", device="cpu"),
        amr=SimpleNamespace(enabled=False, model_path=str(Path("missing-model")), device="cpu"),
        model_dump_json=lambda indent=2: "{}",
    )
    bootstrap_runtime = importlib.import_module("essay_scoring.bootstrap.runtime")
    bootstrap_runtime = importlib.reload(bootstrap_runtime)
    assert bootstrap_runtime.os.environ["TOKENIZERS_PARALLELISM"] == "false"
    assert logging.getLogger("amrlib").level == logging.WARNING
    assert logging.getLogger("penman").level == logging.WARNING
    assert logging.getLogger("huggingface_hub.file_download").level == logging.ERROR
    assert bootstrap_runtime.semantic_model == {"model_name": "mini", "device": "cpu"}
    assert bootstrap_runtime.amr_calculator is None

    config_package.settings = SimpleNamespace(
        app=SimpleNamespace(name="TestApp", log_level="INFO"),
        env="dev",
        semantic=SimpleNamespace(model_name="mini", device="cpu"),
        amr=SimpleNamespace(enabled=True, model_path=str(Path("missing-model")), device="cpu"),
        model_dump_json=lambda indent=2: "{}",
    )
    bootstrap_runtime = importlib.reload(bootstrap_runtime)
    assert bootstrap_runtime.amr_calculator is None

    model_dir = Path.cwd()
    monkeypatch.setattr(amrlib, "load_stog_model", lambda model_dir, device=None: {"model_dir": model_dir, "device": device})
    monkeypatch.setattr(amr_package, "AMRSimilarityCalculator", lambda stog_model: {"stog_model": stog_model})
    config_package.settings = SimpleNamespace(
        app=SimpleNamespace(name="TestApp", log_level="INFO"),
        env="dev",
        semantic=SimpleNamespace(model_name="mini", device="cpu"),
        amr=SimpleNamespace(enabled=True, model_path=str(model_dir), device="cpu"),
        model_dump_json=lambda indent=2: "{}",
    )
    bootstrap_runtime = importlib.reload(bootstrap_runtime)
    assert bootstrap_runtime.amr_calculator == {
        "stog_model": {"model_dir": str(model_dir), "device": "cpu"},
    }
