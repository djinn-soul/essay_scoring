"""Settings loading utilities."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from essay_scoring.config.schema import Settings, VALID_ENVS


def _load_env_file(effective_env: str, project_root: Path) -> None:
    """Load an environment-specific `.env` file if present."""

    env_file_path = project_root / f"{effective_env}.env"
    if env_file_path.exists() and env_file_path.is_file():
        logging.info("Loading environment variables from: %s", env_file_path)
        load_dotenv(dotenv_path=env_file_path, override=False)
    else:
        logging.info("Info: Environment file not found at %s. Skipping manual .env load.", env_file_path)


def _load_yaml_config(effective_env: str, project_root: Path) -> dict:
    """Load YAML configuration for the selected environment."""

    yaml_config_path = project_root / "envs" / f"{effective_env}.yaml"
    file_config: dict = {}
    if yaml_config_path.exists():
        try:
            with yaml_config_path.open("r", encoding="utf-8") as handle:
                loaded_yaml = yaml.safe_load(handle)
            if isinstance(loaded_yaml, dict):
                file_config = loaded_yaml
                logging.info("Successfully loaded YAML config from: %s", yaml_config_path)
            else:
                logging.warning("Warning: YAML file %s did not contain a dictionary. Ignoring.", yaml_config_path)
        except yaml.YAMLError:  # pragma: no cover
            logging.exception("Error parsing YAML file %s", yaml_config_path)
        except Exception:  # pragma: no cover
            logging.exception("Error reading file %s", yaml_config_path)
    else:
        logging.info("Info: YAML config file not found at %s. Skipping.", yaml_config_path)
    return file_config


def _resolve_amr_model_path(model_path: str, project_root: Path) -> str:
    """Resolve AMR model paths across local and Docker environments."""

    if not model_path:
        return model_path

    docker_prefix = "/app/"
    normalized_model_path = model_path.replace("\\", "/")
    if normalized_model_path.startswith(docker_prefix):
        relative_to_app = normalized_model_path.removeprefix(docker_prefix)
        local_candidate = (project_root / Path(relative_to_app)).resolve()
        if local_candidate.exists():
            return str(local_candidate)
        return str(local_candidate)

    configured_path = Path(model_path)
    if not configured_path.is_absolute():
        local_candidate = (project_root / configured_path).resolve()
        if local_candidate.exists():
            return str(local_candidate)
        return str(local_candidate)

    if configured_path.exists():
        return str(configured_path.resolve())

    return model_path


def _normalize_file_config(file_config: dict, project_root: Path) -> dict:
    """Normalize file-based config values that should be environment-aware."""

    normalized_config = file_config.copy()
    amr_config = normalized_config.get("amr")
    if isinstance(amr_config, dict) and isinstance(amr_config.get("model_path"), str):
        normalized_amr_config = amr_config.copy()
        normalized_amr_config["model_path"] = _resolve_amr_model_path(normalized_amr_config["model_path"], project_root)
        normalized_config["amr"] = normalized_amr_config
    return normalized_config


def _validate_and_log_env_settings(settings: Settings, effective_env: str, file_config: dict) -> None:
    """Log whether the resulting settings match the requested environment."""

    if settings.env != effective_env and (
        "env" not in file_config or file_config.get("env", "").lower() != settings.env.lower()
    ):
        logging.info(
            "Warning: Final settings.env ('%s') differs from the loading environment ('%s').",
            settings.env,
            effective_env,
        )
    elif (
        settings.env != effective_env
        and "env" in file_config
        and file_config.get("env", "").lower() == settings.env.lower()
    ):
        return
    else:
        logging.info("Settings.env correctly reflects loading environment: '%s'", settings.env)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate application settings."""

    effective_env = os.getenv("APP_ENV", "dev").lower()
    if effective_env not in VALID_ENVS:
        logging.info("Warning: APP_ENV='%s' is not one of %s. Falling back to 'dev'.", effective_env, VALID_ENVS)
        effective_env = "dev"

    logging.info("--- Loading settings for environment: '%s' ---", effective_env)
    project_root = Path(__file__).resolve().parents[2]

    _load_env_file(effective_env, project_root)
    file_config = _normalize_file_config(_load_yaml_config(effective_env, project_root), project_root)

    try:
        init_data = file_config.copy()
        if "env" not in init_data:
            init_data["env"] = effective_env
        elif init_data.get("env", "").lower() != effective_env:
            logging.warning(
                "Warning: YAML file specifies 'env: %s', which differs from the loading environment '%s'.",
                init_data["env"],
                effective_env,
            )

        settings = Settings(**init_data)
        _validate_and_log_env_settings(settings, effective_env, file_config)
        logging.info("Settings loaded successfully.")
        return settings
    except ValidationError as exc:  # pragma: no cover
        logging.exception("Error validating settings")
        msg = "Failed to load or validate application settings."
        raise SystemExit(msg) from exc
    except Exception as exc:  # pragma: no cover
        logging.exception("An unexpected error occurred during settings initialization")
        msg = "Critical error during settings initialization."
        raise SystemExit(msg) from exc
