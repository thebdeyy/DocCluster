"""Unit tests for modules.kmeans (custom NumPy K-Means)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from modules.kmeans import (
    INIT_FURTHEST,
    INIT_RANDOM,
    CustomKMeans,
    KMeansResult,
    _update_centroids,
    euclidean_distances,
    fit,
)


def _well_separated_blobs() -> np.ndarray:
    """Create 3 cleanly separated 2D clusters (12 points total)."""
    return np.array(
        [
            [0.0, 0.0],
            [0.2, 0.1],
            [-0.1, 0.2],
            [0.1, -0.2],
            [10.0, 10.0],
            [10.2, 9.9],
            [9.8, 10.1],
            [10.1, 10.2],
            [20.0, 0.0],
            [20.2, 0.1],
            [19.9, -0.2],
            [20.1, 0.2],
        ],
        dtype=np.float64,
    )


class TestCustomKMeans:
    @pytest.mark.parametrize("init_method", [INIT_RANDOM, INIT_FURTHEST])
    def test_separates_distinct_clusters_and_returns_expected_shapes(
        self, init_method: str
    ) -> None:
        data = _well_separated_blobs()
        result = fit(data, k=3, initialization=init_method, max_iter=50, random_state=42)

        assert isinstance(result, KMeansResult)
        assert result.labels.shape == (len(data),)
        assert result.centroids.shape == (3, 2)
        assert result.distances.shape == (len(data),)
        assert result.initialization == init_method
        assert result.converged is True
        assert 1 <= result.n_iterations <= 50
        assert len(result.sse_history) == result.n_iterations
        assert len(result.centroid_movement_history) == result.n_iterations
        assert len(set(result.initial_centroid_indices)) == 3

        # Each true blob should map to one unique cluster label.
        g1 = set(result.labels[0:4].tolist())
        g2 = set(result.labels[4:8].tolist())
        g3 = set(result.labels[8:12].tolist())
        assert len(g1) == 1 and len(g2) == 1 and len(g3) == 1
        assert len(g1 | g2 | g3) == 3

    def test_furthest_document_spreads_initial_centroids_across_blobs(self) -> None:
        data = _well_separated_blobs()
        result = fit(data, k=3, initialization="furthest-document", random_state=0)

        # Initial seeds should come from all three distinct blobs.
        seed_groups = {idx // 4 for idx in result.initial_centroid_indices}
        assert seed_groups == {0, 1, 2}

    def test_repeatability_with_random_state(self) -> None:
        data = _well_separated_blobs()
        r1 = fit(data, k=3, initialization=INIT_RANDOM, random_state=123)
        r2 = fit(data, k=3, initialization=INIT_RANDOM, random_state=123)

        assert np.array_equal(r1.labels, r2.labels)
        assert np.allclose(r1.centroids, r2.centroids)
        assert r1.sse_history == r2.sse_history
        assert r1.initial_centroid_indices == r2.initial_centroid_indices

    def test_sparse_matrix_matches_dense_matrix_results(self) -> None:
        dense = _well_separated_blobs()
        sparse_mat = sparse.csr_matrix(dense)

        r_dense = fit(dense, k=3, initialization=INIT_FURTHEST, random_state=7)
        r_sparse = fit(sparse_mat, k=3, initialization=INIT_FURTHEST, random_state=7)

        assert np.array_equal(r_dense.labels, r_sparse.labels)
        assert np.allclose(r_dense.centroids, r_sparse.centroids)
        assert np.allclose(r_dense.sse_history, r_sparse.sse_history)
        assert np.allclose(r_dense.distances, r_sparse.distances)

    def test_sse_is_non_increasing_across_iterations(self) -> None:
        rng = np.random.default_rng(99)
        data = rng.normal(size=(40, 6))
        result = fit(data, k=4, initialization=INIT_RANDOM, max_iter=50, random_state=99)

        assert len(result.sse_history) >= 1
        for earlier, later in zip(result.sse_history, result.sse_history[1:]):
            assert later <= earlier + 1e-9

    def test_max_iter_stops_before_convergence_when_capped_at_one(self) -> None:
        rng = np.random.default_rng(11)
        data = rng.normal(size=(30, 5))
        result = fit(
            data,
            k=4,
            initialization=INIT_RANDOM,
            max_iter=1,
            tolerance=0.0,
            random_state=11,
        )

        assert result.n_iterations == 1
        assert len(result.sse_history) == 1
        assert result.converged is False

    def test_handles_empty_cluster_safely(self) -> None:
        # Force an empty cluster in _update_centroids (cluster 2 has no members).
        data = np.array(
            [[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [10.0, 10.0]],
            dtype=np.float64,
        )
        labels = np.array([0, 0, 1, 1], dtype=np.int64)
        assigned_sq_dists = np.array([0.0, 0.01, 2.0, 25.0], dtype=np.float64)

        updated = _update_centroids(data, labels, k=3, assigned_sq_dists=assigned_sq_dists)

        assert updated.shape == (3, 2)
        assert np.all(np.isfinite(updated))
        # Cluster 2 should be re-seeded with the furthest document (index 3: [10, 10]).
        assert np.allclose(updated[2], [10.0, 10.0])

    def test_handles_identical_documents_without_nan(self) -> None:
        data = np.ones((5, 3), dtype=np.float64)
        result = fit(data, k=3, initialization=INIT_FURTHEST, random_state=0)

        assert result.centroids.shape == (3, 3)
        assert np.all(np.isfinite(result.centroids))
        assert result.final_sse == pytest.approx(0.0)

    def test_euclidean_distances_helper(self) -> None:
        matrix = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float64)
        centroids = np.array([[0.0, 0.0], [3.0, 0.0]], dtype=np.float64)
        dists = euclidean_distances(matrix, centroids)
        assert np.allclose(dists, [[0.0, 3.0], [5.0, 4.0]])

    def test_oo_wrapper_matches_functional_fit(self) -> None:
        data = _well_separated_blobs()
        model = CustomKMeans(k=3, initialization=INIT_FURTHEST, random_state=5)
        result = model.fit(data)
        assert model.result_ is result
        assert result.k == 3


class TestKMeansValidation:
    def test_invalid_k_raises_value_error(self) -> None:
        data = _well_separated_blobs()
        with pytest.raises(ValueError, match="at least 1"):
            fit(data, k=0)
        with pytest.raises(ValueError, match="exceed"):
            fit(data, k=len(data) + 1)
        with pytest.raises(ValueError, match="integer"):
            fit(data, k=True)  # type: ignore[arg-type]

    def test_invalid_initialization_raises_value_error(self) -> None:
        data = _well_separated_blobs()
        with pytest.raises(ValueError, match="Unsupported initialization"):
            fit(data, k=2, initialization="k-means++")

    def test_invalid_max_iter_and_tolerance(self) -> None:
        data = _well_separated_blobs()
        with pytest.raises(ValueError, match="max_iter"):
            fit(data, k=2, max_iter=0)
        with pytest.raises(ValueError, match="tolerance"):
            fit(data, k=2, tolerance=-1e-3)

    def test_empty_or_non_finite_matrix_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one document"):
            fit(np.empty((0, 4)), k=1)
        bad = np.array([[1.0, np.nan], [2.0, 3.0]])
        with pytest.raises(ValueError, match="NaN or infinite"):
            fit(bad, k=1)
