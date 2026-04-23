"""Command-line entrypoint for the essay scoring application."""

from __future__ import annotations

import logging

from essay_scoring.models import EssayScores
from essay_scoring.scoring.orchestrator import score_essay

DEFAULT_ESSAY = "This is a sample essay text."
DEFAULT_REFERENCE = "This is a reference text for comparison."


def main(
    essay: str = DEFAULT_ESSAY,
    reference: str = DEFAULT_REFERENCE,
) -> EssayScores:
    """Score an essay/reference pair and log the result."""

    scores = score_essay(
        essay=essay,
        reference=reference,
    )
    logging.info("Essay scores: %s", scores)
    return scores


if __name__ == "__main__":  # pragma: no cover
    main()
