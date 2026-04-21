"""Pronoun coreference resolution helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from essay_scoring.coreference.constants import (
    PERSONAL_PRONOUN_LEMMAS,
    PROXIMITY_THRESHOLD,
    SINGULAR_THEY_THRESHOLD,
)
from essay_scoring.coreference.features import check_agreement, is_reflexive
from essay_scoring.coreference.syntax import find_speaker, find_subject, is_pleonastic_it

if TYPE_CHECKING:
    from spacy.tokens import Doc, Token


def _resolve_pronoun(
    token: Token,
    doc: Doc,
    *,
    options: dict[str, Any],
) -> tuple[Token | None, float, str]:
    """Resolve a pronoun using lightweight rule-based heuristics."""

    start_search_token_idx = options.get("start_search_token_idx", 0)
    processed_mentions = options.get("processed_mentions", set())
    similarity_threshold = options.get("similarity_threshold", 0.5)
    use_similarity_fallback = options.get("use_similarity_fallback", False)

    is_personal = token.tag_ == "PRP"
    is_possessive = token.tag_ == "PRP$"
    is_relative_possessive = token.tag_ == "WP$"
    is_relative_nonpossessive = token.tag_ in {"WDT", "WP"}
    if not (is_personal or is_possessive or is_relative_possessive or is_relative_nonpossessive):
        return None, 0.0, "N/A"

    if token.lemma_ == "it" and is_pleonastic_it(token):
        processed_mentions.add(token.i)
        return None, 0.0, "N/A"

    if is_reflexive(token):
        subject = find_subject(token)
        return (subject, 0.95, "Reflexive Pronoun -> Subject") if subject else (None, 0.0, "N/A")

    if is_relative_nonpossessive:
        candidate = token.head if token.head.pos_ not in {"ADP", "AUX", "VERB"} else token.head.head
        agrees, _ = check_agreement(token, candidate) if candidate.pos_ in {"NOUN", "PRON", "PROPN"} else (False, False)
        return (candidate, 0.92, "Relative Pronoun -> Syntactic Head") if agrees else (None, 0.0, "N/A")

    if token.lemma_ in {"i", "me", "my", "our", "us", "we"}:
        speaker = find_speaker(token)
        if speaker:
            agrees, _ = check_agreement(token, speaker)
            if agrees:
                return speaker, 0.90, "Quoted Pronoun -> Speaker"

    best_candidate: Token | None = None
    best_score = 0.0
    best_rule = "N/A"
    label = "Possessive Antecedent" if (is_possessive or is_relative_possessive) else "Std Pronoun"
    for index in range(token.i - 1, start_search_token_idx - 1, -1):
        candidate = doc[index]
        if candidate.pos_ not in {"NOUN", "PRON", "PROPN"} or is_reflexive(candidate):
            continue
        agrees, singular_they = check_agreement(token, candidate)
        if not agrees:
            continue

        distance = token.i - candidate.i
        proximity = max(0.1, 1.0 - (distance / (50.0 if (is_possessive or is_relative_possessive) else 75.0)))
        score = 0.6 if (is_possessive or is_relative_possessive) else 0.15
        if candidate.ent_type_ == "PERSON":
            score = max(score, 0.75 if (is_possessive or is_relative_possessive) else 0.70)
        elif candidate.ent_type_:
            score = max(score, 0.65)
        if singular_they:
            score = max(score, SINGULAR_THEY_THRESHOLD)
        if candidate.dep_ in {"nsubj", "nsubjpass"}:
            score += 0.15
        if candidate.lemma_ in PERSONAL_PRONOUN_LEMMAS:
            score *= 0.70
        score = min(score * proximity, 1.0)

        if use_similarity_fallback and score < similarity_threshold:
            similarity = token.similarity(candidate)
            if similarity >= similarity_threshold:
                score = min(score + 0.1 + ((similarity - similarity_threshold) / (1.0 - similarity_threshold) * 0.3), 0.9)

        if score > max(PROXIMITY_THRESHOLD, best_score):
            best_candidate = candidate
            best_score = score
            best_rule = label if (is_possessive or is_relative_possessive) else "Std Pronoun: Agreement + Proximity"

    return best_candidate, best_score, best_rule


__all__ = ["_resolve_pronoun"]
