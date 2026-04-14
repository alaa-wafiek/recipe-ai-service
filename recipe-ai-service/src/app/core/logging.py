"""
core/logging.py
───────────────
Centralized structured logging using Loguru.
Import `logger` from this module throughout the project.
"""

import sys

from loguru import logger

from src.app.core.config import get_settings


def setup_logging() -> None:
    """Configure Loguru with appropriate log level and format."""
    settings = get_settings()

    logger.remove()  # Remove default handler

    logger.add(
        sys.stdout,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    logger.add(
        "logs/app.log",
        level=settings.log_level,
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    )


__all__ = ["logger", "setup_logging"]
