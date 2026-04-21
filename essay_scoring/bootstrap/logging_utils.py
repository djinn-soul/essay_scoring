"""Application logging bootstrap utilities."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_rich_available = False
try:
    from rich.console import Console
    from rich.logging import RichHandler

    _rich_available = True
except ImportError:  # pragma: no cover
    Console = None
    RichHandler = None

logger = logging.getLogger("my_app")
_separator_func: Callable[[], None] = lambda: logging.info("-" * 50)


def setup_global_logger(
    log_level: str | int = "INFO",
    app_name: str = "Application",
    *,
    force_basic_logging: bool = False,
) -> None:
    """Configure root logging with Rich when available or standard logging otherwise."""

    global _separator_func
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.root.setLevel(log_level)

    if _rich_available and RichHandler and Console and not force_basic_logging:
        rich_handler = RichHandler(
            level=log_level,
            show_path=False,
            show_level=True,
            show_time=True,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
            markup=True,
            console=Console(stderr=True),
        )
        logging.root.addHandler(rich_handler)
        console_for_print = Console()
        _separator_func = lambda: console_for_print.print("-" * 50, style="dim")
        initial_logger = logging.getLogger(app_name) if app_name else logging.root
        initial_logger.setLevel(log_level)
        initial_logger.info("Starting %s [bold green](using Rich logging)[/bold green]", app_name)
        return

    if not _rich_available and not force_basic_logging:
        print(
            "WARNING: rich library not found. Falling back to basic logging. "
            "Install with 'pip install rich' for enhanced output.",
        )
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", force=True)
    _separator_func = lambda: logging.info("-" * 50)
    initial_logger = logging.getLogger(app_name) if app_name else logging.root
    initial_logger.setLevel(log_level)
    initial_logger.info("Starting %s (using standard logging)", app_name)


def get_separator_func() -> Callable[[], None]:
    """Return the configured separator printer."""

    return _separator_func
