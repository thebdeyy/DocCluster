"""Sentence embeddings used as an optional semantic clustering representation."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingError(ValueError):
    """Raised when sentence embeddings cannot be made available."""


@lru_cache(maxsize=1)
def _load_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "Sentence embeddings need the optional sentence-transformers package. "
            "Install the project requirements and try again."
        ) from exc

    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load {MODEL_NAME}. Check the network connection or the local model cache."
        ) from exc


def embed_documents(documents: Sequence[str]) -> np.ndarray:
    """Encode documents as normalized semantic vectors in input order."""
    if not documents:
        raise EmbeddingError("At least one document is required for sentence embeddings.")
    if any(not isinstance(document, str) for document in documents):
        raise TypeError("Every document passed to embeddings must be a string.")

    model = _load_model()
    try:
        vectors = model.encode(
            list(documents),
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise EmbeddingError(f"Could not encode documents with {MODEL_NAME}.") from exc
    return np.asarray(vectors, dtype=float)
