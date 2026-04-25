"""Public API exports for the essay scoring service."""

from essay_scoring.api.app import app, create_app

__all__ = ["app", "create_app"]
