"""Top-level package for the essay scoring application."""

from essay_scoring.cli import main
from essay_scoring.scoring.orchestrator import score_essay

__all__ = ["main", "score_essay"]
