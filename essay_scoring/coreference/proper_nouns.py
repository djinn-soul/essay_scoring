"""Proper-noun coreference resolution helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.tokens import Doc, Token


def _resolve_proper_noun(
    token: Token,
    doc: Doc,
    start_search_token_idx: int,
    processed_mentions: set[int],
) -> tuple[Token | None, float, str]:
    """Resolve a proper noun to an earlier matching proper noun mention."""

    candidates: list[dict[str, object]] = []
    for index in range(token.i - 1, start_search_token_idx - 1, -1):
        candidate = doc[index]
        if candidate.pos_ != "PROPN" or candidate.ent_type_ != "PERSON":
            continue
        if candidate.text == token.text:
            candidates.append(
                {"token": candidate, "score": 0.98, "type": "Exact", "rule": "ON Exact Match", "distance": token.i - index},
            )
        if len(candidate.text.split()) > 1 and len(token.text.split()) == 1 and candidate.text.endswith(token.text):
            previous_token = doc[token.i - 1] if token.i > 0 else None
            if not (previous_token and previous_token.pos_ == "PROPN" and previous_token.ent_iob_ != "O"):
                candidates.append(
                    {
                        "token": candidate,
                        "score": 0.95,
                        "type": "Partial",
                        "rule": "ON Partial Match (Last Name)",
                        "distance": token.i - index,
                    },
                )
    if not candidates:
        return None, 0.0, "N/A"

    candidates.sort(key=lambda item: (-float(item["score"]), int(item["distance"])))
    best = candidates[0]
    if best["type"] == "Exact":
        for candidate in candidates:
            if candidate["type"] == "Partial" and best["token"].text in candidate["token"].text.split():
                best = candidate
                break
    best_token = best["token"]
    if best_token.i == token.i or best_token.i in processed_mentions:
        return None, 0.0, "N/A"
    return best_token, float(best["score"]), str(best["rule"])


__all__ = ["_resolve_proper_noun"]
