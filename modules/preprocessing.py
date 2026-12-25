"""Language-neutral text cleanup for document clustering."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any


def preprocess_text(text: object, *, stop_words: Iterable[str] | None = None) -> str:
    """Normalize case and punctuation while retaining Unicode letters and digits.

    Stop words are opt-in because applying an English list to an unknown or
    multilingual collection would silently damage its content. Text is split
    at every non-letter/digit character; language-specific word segmentation
    (including Khmer segmentation) is outside this language-neutral step.
    """
    if not isinstance(text, str):
        return ""

    normalized = text.casefold()
    tokens: list[str] = []
    current: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if category[0] in {"L", "N", "M"}:
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))

    excluded = {word.casefold() for word in stop_words or ()}
    return " ".join(token for token in tokens if token not in excluded)


def preprocess_documents(
    documents: list[Mapping[str, Any]], *, stop_words: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """Return copied records in the same order with a ``processed_content`` field."""
    configured_stop_words = tuple(stop_words or ())
    return [
        {
            **document,
            "processed_content": preprocess_text(
                document.get("content"), stop_words=configured_stop_words
            ),
        }
        for document in documents
    ]
