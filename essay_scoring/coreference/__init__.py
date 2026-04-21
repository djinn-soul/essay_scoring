"""Coreference package exports."""

from essay_scoring.coreference.constants import (
    COLLECTIVE_NOUNS,
    NAME_GENDER,
    NEUTER_NOUNS,
    PERSONAL_PRONOUN_LEMMAS,
    PROXIMITY_THRESHOLD,
    REPORTING_VERBS,
    SINGULAR_THEY_THRESHOLD,
)
from essay_scoring.coreference.example import SAMPLE_TEXTS, run_coreference_example
from essay_scoring.coreference.features import check_agreement, get_gender, get_number, is_reflexive
from essay_scoring.coreference.resolver import rule_based_coref_resolution_v4
from essay_scoring.coreference.resources import DETECTOR, get_coreference_nlp, nlp
from essay_scoring.coreference.syntax import (
    _check_clausal_complements,
    _check_cleft_construction,
    _check_time_attributes,
    _check_weather_verbs,
    find_speaker,
    find_subject,
    is_pleonastic_it,
)

__all__ = [
    "COLLECTIVE_NOUNS",
    "DETECTOR",
    "NAME_GENDER",
    "NEUTER_NOUNS",
    "PERSONAL_PRONOUN_LEMMAS",
    "PROXIMITY_THRESHOLD",
    "REPORTING_VERBS",
    "SAMPLE_TEXTS",
    "SINGULAR_THEY_THRESHOLD",
    "_check_clausal_complements",
    "_check_cleft_construction",
    "_check_time_attributes",
    "_check_weather_verbs",
    "check_agreement",
    "find_speaker",
    "find_subject",
    "get_coreference_nlp",
    "get_gender",
    "get_number",
    "is_pleonastic_it",
    "is_reflexive",
    "nlp",
    "rule_based_coref_resolution_v4",
    "run_coreference_example",
]
