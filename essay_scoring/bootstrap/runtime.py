"""Application runtime bootstrap."""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sentence_transformers import SentenceTransformer

from essay_scoring.bootstrap.logging_utils import setup_global_logger
from essay_scoring.config import settings
from essay_scoring.config import runtime as config_runtime
from essay_scoring.models import SimilarityCalculatorConfig

spacy_model = config_runtime.spacy_model

log_level_to_use = os.getenv("LOG_LEVEL", settings.app.log_level).upper()

try:
    setup_global_logger(
        log_level=log_level_to_use,
        app_name=settings.app.name,
    )
except NameError:  # pragma: no cover
    logging.basicConfig(level=log_level_to_use)
    logging.warning("`setup_global_logger` not found. Using basic logging configuration.")
except Exception:  # pragma: no cover
    logging.basicConfig(level=log_level_to_use)
    logging.exception("Failed to setup global logger via `setup_global_logger`. Using basic logging configuration.")

app_logger = logging.getLogger(settings.app.name)
logging.getLogger("amrlib").setLevel(logging.WARNING)
logging.getLogger("penman").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub.file_download").setLevel(logging.ERROR)
app_logger.info("Application settings loaded successfully for environment: '%s'", settings.env)
app_logger.debug("Full application settings object: %s", settings.model_dump_json(indent=2))

app_logger.info(
    "Initializing global semantic model '%s' on device '%s'...",
    settings.semantic.model_name,
    settings.semantic.device,
)
try:
    semantic_model = SentenceTransformer(
        settings.semantic.model_name,
        device=settings.semantic.device,
    )
    app_logger.info("Global semantic model '%s' initialized successfully.", settings.semantic.model_name)
except Exception:  # pragma: no cover
    app_logger.exception(
        "Failed to initialize global semantic model '%s'. Semantic similarity features will likely fail.",
        settings.semantic.model_name,
    )
    semantic_model = None

similarity_config = SimilarityCalculatorConfig()
app_logger.debug("Default SimilarityCalculatorConfig initialized: %s", similarity_config.model_dump_json(indent=2))

amr_calculator = None
if settings.amr.enabled:
    model_path = settings.amr.model_path
    if model_path and Path(model_path).exists():
        try:
            import amrlib
            from essay_scoring.amr import AMRSimilarityCalculator

            stog_model = amrlib.load_stog_model(model_dir=model_path, device=settings.amr.device)
            amr_calculator = AMRSimilarityCalculator(stog_model=stog_model)
            app_logger.info("AMR model loaded from '%s' on device '%s'.", model_path, settings.amr.device)
        except Exception:  # pragma: no cover
            app_logger.exception("Failed to load AMR model. AMR scoring will be disabled.")
    else:
        app_logger.warning("AMR enabled but model_path '%s' does not exist. AMR scoring will be disabled.", model_path)
