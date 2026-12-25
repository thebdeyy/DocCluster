"""Custom K-Means clustering implemented from scratch with NumPy.

This module implements K-Means without calling ``sklearn.cluster.KMeans`` or
any other pre-built K-Means solver. It operates directly on both sparse
``scipy.sparse`` TF-IDF matrices (without converting the full document matrix
to a dense array) and dense NumPy arrays, using Euclidean distance for document
assignment and centroid updates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

INIT_RANDOM = "Random"
INIT_FURTHEST = "Furthest-Document"

_INIT_ALIASES: dict[str, str] = {
    "random": INIT_RANDOM,
    "furthest-document": INIT_FURTHEST,
    "furthest_document": INIT_FURTHEST,
    "furthest document": INIT_FURTHEST,
    "furthest": INIT_FURTHEST,
}


@dataclass(frozen=True)
class KMeansResult:
    """Structured result returned by custom K-Means clustering."""

    labels: np.ndarray
    centroids: np.ndarray
    sse_history: list[float]
    n_iterations: int
    converged: bool
    initialization: str
    centroid_movement_history: list[float]
    distances: np.ndarray
    initial_centroid_indices: list[int]

    @property
    def k(self) -> int:
        return int(self.centroids.shape[0])

    @property
    def final_sse(self) -> float:
        return float(self.sse_history[-1]) if self.sse_history else 0.0


def normalize_initialization(initialization: str) -> str:
    """Normalize initialization strategy names to ``Random`` or ``Furthest-Document``."""
    if not isinstance(initialization, str):
        raise ValueError("initialization must be a string ('Random' or 'Furthest-Document').")
    key = initialization.strip().casefold()
    canonical = _INIT_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported initialization strategy: {initialization!r}. "
            f"Expected {INIT_RANDOM!r} or {INIT_FURTHEST!r}."
        )
    return canonical


def _prepare_matrix(matrix: Any) -> sparse.csr_matrix | np.ndarray:
    """Validate and normalize the input feature matrix without densifying sparse inputs."""
    if sparse.issparse(matrix):
        prepared = matrix.tocsr().astype(np.float64, copy=False)
    else:
        prepared = np.asarray(matrix, dtype=np.float64)

    if prepared.ndim != 2:
        raise ValueError(f"Input matrix must be 2-dimensional; got shape {prepared.shape}.")
    n_samples, n_features = prepared.shape
    if n_samples == 0:
        raise ValueError("Input matrix must contain at least one document.")
    if n_features == 0:
        raise ValueError("Input matrix must contain at least one feature.")

    if sparse.issparse(prepared):
        if prepared.data.size and not np.all(np.isfinite(prepared.data)):
            raise ValueError("Input matrix contains NaN or infinite values.")
    elif not np.all(np.isfinite(prepared)):
        raise ValueError("Input matrix contains NaN or infinite values.")

    return prepared


def _row_squared_norms(matrix: sparse.csr_matrix | np.ndarray) -> np.ndarray:
    """Compute squared L2 norm for each row without densifying sparse matrices."""
    if sparse.issparse(matrix):
        return np.asarray(matrix.multiply(matrix).sum(axis=1), dtype=np.float64).ravel()
    return np.einsum("ij,ij->i", matrix, matrix)


def _extract_row_dense(matrix: sparse.csr_matrix | np.ndarray, index: int) -> np.ndarray:
    """Extract a single document vector as a 1D float64 NumPy array."""
    row = matrix[index]
    if sparse.issparse(row):
        return np.asarray(row.toarray(), dtype=np.float64).ravel()
    return np.asarray(row, dtype=np.float64).ravel().copy()


def _extract_rows_dense(matrix: sparse.csr_matrix | np.ndarray, indices: list[int]) -> np.ndarray:
    """Extract selected document rows as a dense ``(len(indices), n_features)`` array."""
    subset = matrix[indices]
    if sparse.issparse(subset):
        return np.asarray(subset.toarray(), dtype=np.float64)
    return np.asarray(subset, dtype=np.float64).copy()


def squared_euclidean_distances(
    matrix: sparse.csr_matrix | np.ndarray,
    centroids: np.ndarray,
    *,
    row_norms_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Compute squared Euclidean distances between every document and every centroid.

    Uses the algebraic identity ``||x - c||^2 = ||x||^2 + ||c||^2 - 2 (x . c)``
    so sparse TF-IDF matrices remain sparse during multiplication.
    """
    if row_norms_sq is None:
        row_norms_sq = _row_squared_norms(matrix)
    centroid_norms_sq = np.einsum("ij,ij->i", centroids, centroids)
    dot_products = np.asarray(matrix @ centroids.T, dtype=np.float64)
    sq_dists = row_norms_sq[:, None] + centroid_norms_sq[None, :] - 2.0 * dot_products
    return np.maximum(sq_dists, 0.0)


def euclidean_distances(
    matrix: sparse.csr_matrix | np.ndarray,
    centroids: np.ndarray,
    *,
    row_norms_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Euclidean distances between every document and every centroid."""
    return np.sqrt(
        squared_euclidean_distances(matrix, centroids, row_norms_sq=row_norms_sq)
    )


def _initialize_random(
    matrix: sparse.csr_matrix | np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[int]]:
    """Select ``k`` distinct documents uniformly at random as initial centroids."""
    n_samples = matrix.shape[0]
    indices = [int(i) for i in rng.choice(n_samples, size=k, replace=False)]
    centroids = _extract_rows_dense(matrix, indices)
    return centroids, indices


def _initialize_furthest_document(
    matrix: sparse.csr_matrix | np.ndarray,
    k: int,
    rng: np.random.Generator,
    row_norms_sq: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Select ``k`` initial centroids via deterministic-step farthest-first traversal.

    1. Choose the first document index using ``rng`` (repeatable via ``random_state``).
    2. Repeatedly select the remaining document whose minimum squared Euclidean
       distance to the already-selected centroids is largest.
    """
    n_samples = matrix.shape[0]
    first_idx = int(rng.integers(0, n_samples))
    selected: list[int] = [first_idx]

    first_vec = _extract_row_dense(matrix, first_idx)[None, :]
    min_sq_dists = squared_euclidean_distances(
        matrix, first_vec, row_norms_sq=row_norms_sq
    ).ravel()
    min_sq_dists[first_idx] = -np.inf

    for _ in range(1, k):
        next_idx = int(np.argmax(min_sq_dists))
        selected.append(next_idx)
        next_vec = _extract_row_dense(matrix, next_idx)[None, :]
        dist_to_next = squared_euclidean_distances(
            matrix, next_vec, row_norms_sq=row_norms_sq
        ).ravel()
        min_sq_dists = np.minimum(min_sq_dists, dist_to_next)
        for chosen in selected:
            min_sq_dists[chosen] = -np.inf

    centroids = _extract_rows_dense(matrix, selected)
    return centroids, selected


def _update_centroids(
    matrix: sparse.csr_matrix | np.ndarray,
    labels: np.ndarray,
    k: int,
    assigned_sq_dists: np.ndarray,
) -> np.ndarray:
    """Recompute centroids as cluster means, re-seeding any empty cluster safely."""
    n_features = matrix.shape[1]
    new_centroids = np.empty((k, n_features), dtype=np.float64)
    empty_clusters: list[int] = []

    for cluster_id in range(k):
        members = np.flatnonzero(labels == cluster_id)
        if members.size == 0:
            empty_clusters.append(cluster_id)
            continue
        mean_vec = matrix[members].mean(axis=0)
        new_centroids[cluster_id] = np.asarray(mean_vec, dtype=np.float64).ravel()

    if empty_clusters:
        # Re-seed each empty cluster with the document furthest from its
        # currently assigned centroid, ensuring distinct picks per empty cluster.
        candidate_scores = assigned_sq_dists.copy()
        for cluster_id in empty_clusters:
            furthest_doc = int(np.argmax(candidate_scores))
            new_centroids[cluster_id] = _extract_row_dense(matrix, furthest_doc)
            candidate_scores[furthest_doc] = -np.inf

    return new_centroids


def _validate_parameters(
    n_samples: int,
    k: int,
    max_iter: int,
    tolerance: float,
) -> None:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer.")
    if k < 1:
        raise ValueError(f"k must be at least 1; got {k}.")
    if k > n_samples:
        raise ValueError(
            f"k ({k}) cannot exceed the number of documents ({n_samples})."
        )
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1; got {max_iter}.")
    if not isinstance(tolerance, (int, float, np.floating)) or not math.isfinite(float(tolerance)) or tolerance < 0:
        raise ValueError(f"tolerance must be a finite number >= 0; got {tolerance}.")


def fit(
    matrix: sparse.spmatrix | np.ndarray,
    k: int,
    initialization: str = INIT_FURTHEST,
    max_iter: int = 100,
    tolerance: float = 1e-4,
    random_state: int | None = None,
) -> KMeansResult:
    """Cluster document vectors using custom NumPy K-Means with Euclidean distance.

    Parameters
    ----------
    matrix:
        2D sparse CSR/CSC/COO matrix or dense NumPy array of shape
        ``(n_documents, n_features)``.
    k:
        Number of clusters (``1 <= k <= n_documents``).
    initialization:
        Either ``"Furthest-Document"`` or ``"Random"`` (case-insensitive).
    max_iter:
        Maximum number of assignment/update iterations (``>= 1``).
    tolerance:
        Convergence threshold on the Frobenius norm of centroid movement.
    random_state:
        Optional integer seed for reproducible initialization.
    """
    prepared = _prepare_matrix(matrix)
    n_samples = int(prepared.shape[0])
    _validate_parameters(n_samples, k, max_iter, tolerance)
    init_strategy = normalize_initialization(initialization)

    rng = np.random.default_rng(random_state)
    row_norms_sq = _row_squared_norms(prepared)

    if init_strategy == INIT_RANDOM:
        centroids, initial_indices = _initialize_random(prepared, int(k), rng)
    else:
        centroids, initial_indices = _initialize_furthest_document(
            prepared, int(k), rng, row_norms_sq
        )

    sse_history: list[float] = []
    movement_history: list[float] = []
    prev_labels: np.ndarray | None = None
    converged = False
    n_iterations = 0
    labels = np.zeros(n_samples, dtype=np.int64)
    assigned_sq_dists = np.zeros(n_samples, dtype=np.float64)
    sample_indices = np.arange(n_samples)

    for iteration in range(1, int(max_iter) + 1):
        n_iterations = iteration

        # 1. Assign each document to its nearest centroid by Euclidean distance.
        sq_dists = squared_euclidean_distances(
            prepared, centroids, row_norms_sq=row_norms_sq
        )
        labels = np.argmin(sq_dists, axis=1).astype(np.int64)
        assigned_sq_dists = sq_dists[sample_indices, labels]

        # 2. Update centroids to cluster means (re-seeding empty clusters safely).
        new_centroids = _update_centroids(prepared, labels, int(k), assigned_sq_dists)
        movement = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids

        # 3. Compute post-update SSE for the current partition and centroids.
        post_sq_dists = squared_euclidean_distances(
            prepared, centroids, row_norms_sq=row_norms_sq
        )
        assigned_sq_dists = post_sq_dists[sample_indices, labels]
        sse = float(np.sum(assigned_sq_dists))

        sse_history.append(sse)
        movement_history.append(movement)

        labels_unchanged = prev_labels is not None and np.array_equal(labels, prev_labels)
        if movement <= float(tolerance) or labels_unchanged:
            converged = True
            break

        prev_labels = labels.copy()

    return KMeansResult(
        labels=labels,
        centroids=centroids,
        sse_history=sse_history,
        n_iterations=n_iterations,
        converged=converged,
        initialization=init_strategy,
        centroid_movement_history=movement_history,
        distances=np.sqrt(np.maximum(assigned_sq_dists, 0.0)),
        initial_centroid_indices=initial_indices,
    )


class CustomKMeans:
    """Object-oriented wrapper around ``modules.kmeans.fit``."""

    def __init__(
        self,
        k: int,
        *,
        initialization: str = INIT_FURTHEST,
        max_iter: int = 100,
        tolerance: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.k = k
        self.initialization = initialization
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state
        self.result_: KMeansResult | None = None

    def fit(self, matrix: sparse.spmatrix | np.ndarray) -> KMeansResult:
        """Fit custom K-Means on ``matrix`` and store/return the ``KMeansResult``."""
        self.result_ = fit(
            matrix,
            k=self.k,
            initialization=self.initialization,
            max_iter=self.max_iter,
            tolerance=self.tolerance,
            random_state=self.random_state,
        )
        return self.result_
