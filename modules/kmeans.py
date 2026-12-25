"""Explainable custom K-Means implementation for dense or sparse matrices."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import sparse


class KMeansError(ValueError):
    """Raised for invalid input or clustering parameters."""


def _as_dense_rows(matrix: Any, indices: Sequence[int]) -> np.ndarray:
    selected = matrix[indices]
    return selected.toarray() if sparse.issparse(selected) else np.asarray(selected, dtype=float)


def _squared_distances(matrix: Any, centroids: np.ndarray) -> np.ndarray:
    """Compute all squared Euclidean distances without densifying the corpus."""
    if sparse.issparse(matrix):
        row_norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).reshape(-1, 1)
        products = matrix @ centroids.T
        products = products.toarray() if sparse.issparse(products) else np.asarray(products)
    else:
        values = np.asarray(matrix, dtype=float)
        row_norms = np.einsum("ij,ij->i", values, values)[:, None]
        products = values @ centroids.T
    centroid_norms = np.einsum("ij,ij->i", centroids, centroids)[None, :]
    return np.maximum(row_norms + centroid_norms - 2.0 * products, 0.0)


def _initialize(matrix: Any, k: int, method: str, rng: np.random.Generator) -> np.ndarray:
    n_documents = matrix.shape[0]
    if method == "random":
        indices = rng.choice(n_documents, size=k, replace=False).tolist()
    elif method == "furthest_document":
        indices = [int(rng.integers(n_documents))]
        min_distances = _squared_distances(matrix, _as_dense_rows(matrix, indices)).min(axis=1)
        min_distances[indices[0]] = -1
        while len(indices) < k:
            next_index = int(np.argmax(min_distances))
            indices.append(next_index)
            new_centroid = _as_dense_rows(matrix, [next_index])
            min_distances = np.minimum(min_distances, _squared_distances(matrix, new_centroid)[:, 0])
            min_distances[indices] = -1
    else:
        raise KMeansError("initialization must be 'random' or 'furthest_document'.")
    return _as_dense_rows(matrix, indices)


def fit(
    matrix: Any,
    k: int,
    initialization: str = "random",
    max_iter: int = 100,
    tolerance: float = 1e-4,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Fit K-Means using Euclidean distance and return labels and run history.

    Furthest-Document chooses its first row randomly using ``random_state``;
    subsequent seeds maximize distance from their nearest chosen seed.
    Empty clusters retain their previous centroid, avoiding NaN values.
    """
    if not (sparse.issparse(matrix) or isinstance(matrix, np.ndarray)):
        raise TypeError("matrix must be a NumPy array or SciPy sparse matrix.")
    if len(matrix.shape) != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise KMeansError("matrix must contain documents and at least one feature.")
    if not np.issubdtype(matrix.dtype, np.number):
        raise TypeError("matrix values must be numeric.")
    if sparse.issparse(matrix):
        finite = np.isfinite(matrix.data).all()
    else:
        finite = np.isfinite(matrix).all()
    if not finite:
        raise KMeansError("matrix cannot contain NaN or infinite values.")
    n_documents = matrix.shape[0]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= int(k) <= n_documents:
        raise KMeansError("k must be an integer between 1 and the number of documents.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise KMeansError("max_iter must be a positive integer.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise KMeansError("tolerance must be a finite non-negative number.")
    method = initialization.casefold().replace("-", "_")
    if method not in {"random", "furthest_document"}:
        raise KMeansError("initialization must be 'random' or 'furthest_document'.")

    rng = np.random.default_rng(random_state)
    centroids = _initialize(matrix, int(k), method, rng)
    sse_history: list[float] = []
    movement_history: list[float] = []
    converged = False
    labels = np.zeros(n_documents, dtype=int)

    for _ in range(int(max_iter)):
        distances = _squared_distances(matrix, centroids)
        labels = np.argmin(distances, axis=1)
        updated = centroids.copy()
        for cluster_index in range(int(k)):
            members = np.flatnonzero(labels == cluster_index)
            if members.size:
                if sparse.issparse(matrix):
                    updated[cluster_index] = np.asarray(matrix[members].mean(axis=0)).reshape(-1)
                else:
                    updated[cluster_index] = np.asarray(matrix[members], dtype=float).mean(axis=0)

        movement = float(np.linalg.norm(updated - centroids))
        updated_distances = _squared_distances(matrix, updated)
        updated_labels = np.argmin(updated_distances, axis=1)
        sse = float(updated_distances[np.arange(n_documents), updated_labels].sum())
        sse_history.append(sse)
        movement_history.append(movement)
        centroids = updated
        labels = updated_labels
        if movement <= tolerance:
            converged = True
            break

    return {
        "labels": labels,
        "centroids": centroids,
        "sse_history": sse_history,
        "n_iterations": len(sse_history),
        "converged": converged,
        "initialization": method,
        "centroid_movement_history": movement_history,
    }
