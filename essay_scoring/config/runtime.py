"""Runtime-loaded configuration objects."""

from __future__ import annotations

import logging

import spacy

from essay_scoring.config.loader import get_settings

settings = get_settings()

try:
    spacy_model = spacy.load(settings.spacy_config.model_name)
    logging.info("spaCy model '%s' loaded successfully at import time.", settings.spacy_config.model_name)
except OSError:
    logging.exception(
        "Failed to load spaCy model '%s' at import time. spaCy-dependent features will not be available.",
        settings.spacy_config.model_name,
    )
    spacy_model = None
except Exception:
    logging.exception(
        "An unexpected error occurred while loading spaCy model '%s' at import time.",
        settings.spacy_config.model_name,
    )
    spacy_model = None
