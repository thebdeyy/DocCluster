"""Text preprocessing utilities for DocCluster.

This module cleans raw document text before TF-IDF vectorization. It is
deliberately free of Streamlit imports so it can be tested and reused
independently of the UI.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

_NULL_LIKE = frozenset({"nan", "none", "null", "<na>"})
_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_POSSESSIVE_PATTERN = re.compile(r"['’]s\b")
_APOSTROPHE_PATTERN = re.compile(r"['’]")
_NON_WORD_PATTERN = re.compile(r"[^\w\s]+")
_UNDERSCORE_PATTERN = re.compile(r"_+")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _coerce_text(value: Any) -> str:
    """Convert arbitrary input to a string, mapping missing values to ``""``."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value)
    if text.strip().casefold() in _NULL_LIKE:
        return ""
    return text


def preprocess_text(
    text: Any,
    *,
    min_token_length: int = 2,
    remove_digits_only: bool = False,
) -> str:
    """Clean a single document string for topic discovery.

    Steps applied:
    1. Safely coerce missing/null-like values to an empty string.
    2. Normalize Unicode (NFKC) and lowercase.
    3. Strip URLs and email addresses.
    4. Remove possessive ``'s`` and apostrophes while keeping words intact.
    5. Replace remaining punctuation and underscores with spaces.
    6. Collapse whitespace and optionally filter very short or numeric-only tokens.
    """
    raw = _coerce_text(text)
    if not raw:
        return ""

    cleaned = unicodedata.normalize("NFKC", raw).lower()
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _EMAIL_PATTERN.sub(" ", cleaned)
    cleaned = _POSSESSIVE_PATTERN.sub("", cleaned)
    cleaned = _APOSTROPHE_PATTERN.sub("", cleaned)
    cleaned = _NON_WORD_PATTERN.sub(" ", cleaned)
    cleaned = _UNDERSCORE_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = cleaned.split()
    if min_token_length > 1:
        tokens = [token for token in tokens if len(token) >= min_token_length]
    if remove_digits_only:
        tokens = [token for token in tokens if not token.isdigit()]

    return " ".join(tokens)


def preprocess_documents(
    records: Sequence[dict[str, Any]],
    *,
    text_field: str = "content",
    include_title: bool = False,
    min_token_length: int = 2,
    remove_digits_only: bool = False,
) -> list[dict[str, Any]]:
    """Return copies of ``records`` with a ``processed_text`` field attached.

    Document order, IDs, and metadata are preserved. The ``category`` field is
    never included in the cleaned text so ground-truth labels cannot leak into
    unsupervised clustering.
    """
    processed: list[dict[str, Any]] = []
    for record in records:
        content_raw = _coerce_text(record.get(text_field))
        if include_title:
            title_raw = _coerce_text(record.get("title"))
            if title_raw and not content_raw.casefold().startswith(title_raw.casefold()):
                combined = f"{title_raw} {content_raw}".strip()
            else:
                combined = content_raw or title_raw
        else:
            combined = content_raw

        entry = dict(record)
        entry["processed_text"] = preprocess_text(
            combined,
            min_token_length=min_token_length,
            remove_digits_only=remove_digits_only,
        )
        processed.append(entry)
    return processed


def extract_processed_texts(
    records: Sequence[dict[str, Any]],
    *,
    text_field: str = "content",
    include_title: bool = False,
    min_token_length: int = 2,
    remove_digits_only: bool = False,
) -> list[str]:
    """Convenience helper returning only the ordered list of cleaned strings."""
    processed = preprocess_documents(
        records,
        text_field=text_field,
        include_title=include_title,
        min_token_length=min_token_length,
        remove_digits_only=remove_digits_only,
    )
    return [str(record["processed_text"]) for record in processed]
