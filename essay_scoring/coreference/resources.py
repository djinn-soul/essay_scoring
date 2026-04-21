"""Shared resources for coreference resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gender_guesser.detector as gender

from essay_scoring.config.runtime import spacy_model

if TYPE_CHECKING:
    from spacy.tokens import Language

nlp = spacy_model
DETECTOR = gender.Detector(case_sensitive=False)


def get_coreference_nlp() -> Language:
    """Return the configured spaCy model for coreference resolution."""

    if nlp is None:
        msg = "spaCy model is not available for coreference resolution."
        raise RuntimeError(msg)
    return nlp


__all__ = ["DETECTOR", "get_coreference_nlp", "nlp"]
