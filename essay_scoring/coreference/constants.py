"""Constants for rule-based coreference resolution."""

from __future__ import annotations

PROXIMITY_THRESHOLD = 0.05
SINGULAR_THEY_THRESHOLD = 0.70

COLLECTIVE_NOUNS = {"class", "committee", "company", "government", "group", "jury", "party", "staff", "team"}
REPORTING_VERBS = {"add", "argue", "ask", "claim", "explain", "note", "reply", "report", "say", "shout", "state", "tell", "whisper"}
PERSONAL_PRONOUN_LEMMAS = {"he", "i", "it", "she", "they", "we", "you"}
NEUTER_NOUNS = {
    "approach",
    "book",
    "car",
    "coffee",
    "company",
    "device",
    "findings",
    "house",
    "job",
    "market",
    "object",
    "painting",
    "party",
    "puzzle",
    "report",
    "software",
    "speech",
    "tool",
    "water",
}

PRONOUN_GENDER = {
    **dict.fromkeys(["he", "him", "himself", "his"], "Masc"),
    **dict.fromkeys(["she", "her", "hers", "herself"], "Fem"),
    "it": "Neut",
}
PRONOUN_NUMBER = {
    **dict.fromkeys(["he", "herself", "himself", "i", "it", "itself", "me", "myself", "she"], "Sing"),
    **dict.fromkeys(["our", "ourselves", "them", "themselves", "they", "us", "we"], "Plur"),
}
SING_TAGS = {"NN", "NNP"}
PLUR_TAGS = {"NNS", "NNPS"}
MASC_NAMES = {"bob", "david", "george", "james", "john", "mike", "paul", "peter", "william"}
FEM_NAMES = {"alice", "ann", "elizabeth", "evelyn", "jane", "kate", "lisa", "mary", "sarah", "susan"}
NAME_GENDER = dict.fromkeys(MASC_NAMES, "Masc")
NAME_GENDER.update(dict.fromkeys(FEM_NAMES, "Fem"))

__all__ = [
    "COLLECTIVE_NOUNS",
    "NAME_GENDER",
    "NEUTER_NOUNS",
    "PERSONAL_PRONOUN_LEMMAS",
    "PLUR_TAGS",
    "PRONOUN_GENDER",
    "PRONOUN_NUMBER",
    "PROXIMITY_THRESHOLD",
    "REPORTING_VERBS",
    "SING_TAGS",
    "SINGULAR_THEY_THRESHOLD",
]
