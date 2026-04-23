"""Syntax-aware helpers for coreference resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

from essay_scoring.coreference.constants import REPORTING_VERBS

if TYPE_CHECKING:
    from spacy.tokens import Token


def find_subject(token: Token) -> Token | None:
    """Find the nearest governing subject for a token."""

    head = token.head
    while head.pos_ not in {"AUX", "VERB"} and head.dep_ != "ROOT" and head.head != head:
        head = head.head
    if head.pos_ not in {"AUX", "VERB"} and head.dep_ != "ROOT":
        return None

    subjects = [child for child in head.children if child.dep_ in {"csubj", "csubjpass", "nsubj", "nsubjpass"}]
    if not subjects:
        return None
    subject = subjects[0]
    if subject.ent_type_ != "PERSON" and subject.pos_ != "PROPN":
        person_tokens = [subtoken for subtoken in subject.subtree if subtoken.ent_type_ == "PERSON" and subtoken.i < subject.i]
        if person_tokens:
            return person_tokens[-1]
    return subject


def find_speaker(pronoun: Token) -> Token | None:
    """Find the likely speaker for a first-person pronoun in quoted speech."""

    current = pronoun
    while current.head != current and current.sent == pronoun.sent:
        governing_verb = current.head
        if governing_verb.lemma_ in REPORTING_VERBS and (
            current.dep_ in {"advcl", "ccomp", "xcomp"} or (current.dep_ == "dobj" and current.pos_ == "PRON")
        ):
            return find_subject(governing_verb)
        if current.dep_ == "nsubj" and governing_verb.dep_ == "ccomp" and governing_verb.head.lemma_ in REPORTING_VERBS:
            return find_subject(governing_verb.head)
        current = current.head
    return None


def _check_weather_verbs(verb: Token) -> bool:
    """Check if the verb is a weather predicate."""

    return verb.lemma_ in {"hail", "lighten", "rain", "snow", "thunder"}


def _check_time_attributes(verb: Token) -> bool:
    """Check if a `be` predicate has time-like attributes."""

    if verb.lemma_ != "be":
        return False
    attribute = next((child for child in verb.children if child.dep_ == "attr"), None)
    if attribute is None:
        return False
    subtree = list(attribute.subtree)
    has_time_entity = attribute.ent_type_ == "TIME" or any(token.ent_type_ == "TIME" for token in subtree)
    has_time_keyword = any(token.text.lower() in {"am", "midnight", "noon", "o'clock", "pm"} for token in subtree)
    has_almost_number = any(child.lemma_ == "almost" and child.dep_ == "advmod" for child in attribute.children) and (
        attribute.like_num or (attribute.text and attribute.text[0].isdigit())
    )
    return has_time_entity or has_time_keyword or has_almost_number


def _check_clausal_complements(verb: Token) -> bool:
    """Check whether a verb governs a clausal complement."""

    return verb.lemma_ in {"appear", "happen", "look", "matter", "seem", "sound", "turn out"} and any(
        child.dep_ in {"acomp", "advcl", "ccomp", "csubj", "xcomp"} for child in verb.children
    )


def _check_cleft_construction(verb: Token) -> bool:
    """Check whether a `be` predicate participates in a cleft construction."""

    attribute = next((child for child in verb.children if child.dep_ == "attr"), None)
    relative_clause = next((child for child in verb.children if child.dep_ == "relcl" and child.head == attribute), None)
    if attribute is None or relative_clause is None or relative_clause.sent != verb.sent:
        return False
    return relative_clause[0].tag_ in {"WDT", "WP"}


def is_pleonastic_it(token: Token) -> bool:
    """Return whether `it` is non-referential."""

    if token.lemma_ != "it":
        return False
    if token.dep_ == "expl":
        return True
    if token.dep_ != "nsubj":
        return False
    verb = token.head
    return (
        verb.pos_ == "VERB"
        and (_check_weather_verbs(verb) or _check_time_attributes(verb) or _check_clausal_complements(verb))
    ) or (
        verb.lemma_ == "be" and verb.pos_ == "AUX" and (_check_time_attributes(verb) or _check_cleft_construction(verb))
    )


__all__ = [
    "_check_clausal_complements",
    "_check_cleft_construction",
    "_check_time_attributes",
    "_check_weather_verbs",
    "find_speaker",
    "find_subject",
    "is_pleonastic_it",
]
