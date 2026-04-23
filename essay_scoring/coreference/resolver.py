"""Public coreference resolution entrypoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from essay_scoring.coreference.pronouns import _resolve_pronoun
from essay_scoring.coreference.proper_nouns import _resolve_proper_noun
from essay_scoring.coreference.resources import get_coreference_nlp

if TYPE_CHECKING:
    from spacy.tokens import Token


def _build_span(token: Token) -> dict[str, Any]:
    """Build a serializable token span payload."""

    return {"text": token.text, "start": token.idx, "end": token.idx + len(token.text)}


def rule_based_coref_resolution_v4(
    text: str,
    similarity_threshold: float = 0.5,
    *,
    use_similarity_fallback: bool = False,
    search_sentences: int = 2,
) -> list[tuple[dict[str, Any], dict[str, Any], float, str]]:
    """Resolve coreference pairs with a rule-based spaCy pipeline."""

    doc = get_coreference_nlp()(text)
    processed_mentions: set[int] = set()
    results: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
    sentences = list(doc.sents)

    for sentence_index, sentence in enumerate(sentences):
        first_sentence_index = max(0, sentence_index - search_sentences + 1)
        start_search_token_idx = sentences[first_sentence_index].start if sentence_index > 0 and search_sentences > 1 else 0
        for index in range(sentence.start, sentence.end):
            token = doc[index]
            if token.i in processed_mentions:
                continue

            antecedent = None
            confidence = 0.0
            rule = "N/A"
            if token.pos_ == "PRON":
                antecedent, confidence, rule = _resolve_pronoun(
                    token,
                    doc,
                    options={
                        "processed_mentions": processed_mentions,
                        "similarity_threshold": similarity_threshold,
                        "start_search_token_idx": start_search_token_idx,
                        "use_similarity_fallback": use_similarity_fallback,
                    },
                )
            elif token.pos_ == "PROPN":
                antecedent, confidence, rule = _resolve_proper_noun(token, doc, start_search_token_idx, processed_mentions)

            if antecedent is None or antecedent.i == token.i:
                continue
            processed_mentions.add(token.i)
            results.append((_build_span(token), _build_span(antecedent), round(confidence, 2), rule))

    return results


__all__ = ["rule_based_coref_resolution_v4"]
