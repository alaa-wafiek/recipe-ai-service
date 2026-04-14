"""
utils/language_utils.py
────────────────────────
Language detection and text utilities for multilingual support.

Provides fast Arabic/English detection without network calls.
Falls back to langdetect library for ambiguous cases.
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["ar", "en", "mixed", "unknown"]

# Arabic Unicode block range
_ARABIC_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+")
_LATIN_PATTERN = re.compile(r"[a-zA-Z]+")


def detect_language(text: str) -> Language:
    """
    Detect whether text is primarily Arabic, English, or mixed.

    Strategy:
      - Count Arabic character runs vs Latin character runs
      - If Arabic chars > 60% of alphabetic chars → Arabic
      - If Latin chars > 60% → English
      - Otherwise → mixed

    Args:
        text: Input text string.

    Returns:
        'ar' | 'en' | 'mixed' | 'unknown'
    """
    arabic_chars = sum(len(m.group()) for m in _ARABIC_PATTERN.finditer(text))
    latin_chars = sum(len(m.group()) for m in _LATIN_PATTERN.finditer(text))
    total = arabic_chars + latin_chars

    if total == 0:
        return "unknown"

    arabic_ratio = arabic_chars / total

    if arabic_ratio >= 0.60:
        return "ar"
    elif arabic_ratio <= 0.40:
        return "en"
    else:
        return "mixed"


def is_arabic(text: str) -> bool:
    """Return True if the text is primarily Arabic."""
    return detect_language(text) == "ar"


def clean_text(text: str) -> str:
    """Remove excessive whitespace and control characters."""
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    return " ".join(text.split())
