"""Sparse TF-IDF vectorization and selected-document cosine similarity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


class VectorizationError(ValueError):
    """Raised when input text cannot produce a usable TF-IDF vocabulary."""


def vectorize_documents(
    documents: Sequence[str], *, min_df: int | float = 1, max_df: int | float = 1.0
) -> dict[str, Any]:
    """Fit a sparse TF-IDF matrix, preserving input order.

    Unigrams and bigrams are retained so short phrases can distinguish topics;
    sublinear TF reduces the impact of repeated words. ``min_df`` and ``max_df``
    control how many documents must contain a term.
    """
    if not documents:
        raise VectorizationError("At least one document is required for TF-IDF.")
    if any(not isinstance(document, str) for document in documents):
        raise TypeError("Every document passed to TF-IDF must be a string.")

    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=min_df,
        max_df=max_df,
    )
    try:
        matrix = vectorizer.fit_transform(documents).tocsr()
    except ValueError as exc:
        raise VectorizationError(
            "No terms remain for TF-IDF. Add more text or relax document-frequency limits."
        ) from exc
    return {
        "matrix": matrix,
        "feature_names": vectorizer.get_feature_names_out(),
        "vectorizer": vectorizer,
    }


def cosine_similarities(
    matrix: sparse.spmatrix,
    document_index: int,
    candidate_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Return cosine similarities from one row to selected rows, without N×N allocation."""
    if not sparse.issparse(matrix) or matrix.ndim != 2:
        raise TypeError("matrix must be a two-dimensional SciPy sparse matrix.")
    rows = matrix.tocsr()
    if not 0 <= document_index < rows.shape[0]:
        raise IndexError("document_index is outside the matrix.")
    selected = np.arange(rows.shape[0]) if candidate_indices is None else np.asarray(candidate_indices, dtype=int)
    if np.any(selected < 0) or np.any(selected >= rows.shape[0]):
        raise IndexError("candidate_indices contains an out-of-range row.")

    query = rows.getrow(document_index)
    candidates = rows[selected]
    dot_products = (candidates @ query.T).toarray().reshape(-1)
    query_norm = np.sqrt(float(query.multiply(query).sum()))
    candidate_norms = np.sqrt(np.asarray(candidates.multiply(candidates).sum(axis=1)).reshape(-1))
    denominator = candidate_norms * query_norm
    return np.divide(dot_products, denominator, out=np.zeros_like(dot_products, dtype=float), where=denominator != 0)
