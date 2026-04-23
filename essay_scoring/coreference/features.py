"""Feature extraction helpers for coreference resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

from essay_scoring.coreference.constants import (
    COLLECTIVE_NOUNS,
    NAME_GENDER,
    NEUTER_NOUNS,
    PLUR_TAGS,
    PRONOUN_GENDER,
    PRONOUN_NUMBER,
    SING_TAGS,
)
from essay_scoring.coreference.resources import DETECTOR

if TYPE_CHECKING:
    from spacy.tokens import Token


def get_gender(token: Token) -> str | None:
    """Determine the coarse gender category for a token."""

    lemma = token.lemma_.lower()
    text = token.text.strip().lower()
    if lemma in PRONOUN_GENDER:
        return PRONOUN_GENDER[lemma]
    if token.morph.get("Gender", []):
        return token.morph.get("Gender", [None])[0]
    if token.ent_type_ == "PERSON":
        if text in NAME_GENDER:
            return NAME_GENDER[text]
        guess = DETECTOR.get_gender(text)
        if guess in {"male", "mostly_male"}:
            return "Masc"
        if guess in {"female", "mostly_female"}:
            return "Fem"
        return "Unspecified"
    if token.pos_ == "NOUN" and lemma in NEUTER_NOUNS:
        return "Neut"
    return "Unspecified"


def get_number(token: Token) -> list[str]:
    """Determine the grammatical number for a token."""

    lemma = token.lemma_.lower()
    if lemma in PRONOUN_NUMBER:
        return [PRONOUN_NUMBER[lemma]]
    number_features = token.morph.get("Number", None)
    if number_features:
        return list(number_features)
    if token.tag_ in SING_TAGS:
        return ["Sing"]
    if token.tag_ in PLUR_TAGS:
        return ["Plur"]
    return ["Sing"]


def check_agreement(pronoun: Token, candidate: Token) -> tuple[bool, bool]:
    """Check number and gender agreement for a pronoun/candidate pair."""

    pronoun_number = set(get_number(pronoun))
    candidate_number = set(get_number(candidate))
    singular_they = "Sing" in candidate_number and pronoun.lemma_ == "they" and (
        candidate.ent_type_ == "PERSON" or candidate.lemma_ == "friend"
    )
    collective_noun = "Plur" in pronoun_number and "Sing" in candidate_number and (
        candidate.ent_type_ == "ORG" or candidate.lemma_ in COLLECTIVE_NOUNS
    )
    if not pronoun_number.intersection(candidate_number) and not singular_they and not collective_noun:
        return False, False

    pronoun_gender = get_gender(pronoun)
    candidate_gender = get_gender(candidate)
    if pronoun_gender == "Neut":
        return candidate_gender == "Neut", False
    if candidate_gender != "Unspecified" and pronoun_gender != "Unspecified" and candidate_gender != pronoun_gender:
        return False, False
    return True, singular_they


def is_reflexive(token: Token) -> bool:
    """Return whether a token is a reflexive pronoun."""

    return token.tag_ == "PRP" and token.lemma_.endswith("self")


__all__ = ["check_agreement", "get_gender", "get_number", "is_reflexive"]
