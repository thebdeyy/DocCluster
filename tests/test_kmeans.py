import numpy as np
import pytest
from scipy import sparse

from modules.kmeans import KMeansError, fit


@pytest.mark.parametrize("initialization", ["random", "furthest_document"])
def test_sparse_kmeans_assigns_all_rows_and_tracks_sse(initialization: str) -> None:
    matrix = sparse.csr_matrix([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])

    result = fit(matrix, 2, initialization=initialization, random_state=8)

    assert result["labels"].shape == (4,)
    assert set(result["labels"]) == {0, 1}
    assert result["centroids"].shape == (2, 2)
    assert result["n_iterations"] == len(result["sse_history"])
    assert result["sse_history"][-1] <= result["sse_history"][0]
    assert np.isfinite(result["centroids"]).all()
    assert result["converged"] is True


def test_random_initialization_is_deterministic() -> None:
    matrix = np.array([[0.0], [1.0], [10.0], [11.0]])

    first = fit(matrix, 2, random_state=25)
    second = fit(matrix, 2, random_state=25)

    np.testing.assert_array_equal(first["labels"], second["labels"])
    np.testing.assert_allclose(first["centroids"], second["centroids"])


def test_k_validation_and_iteration_limit() -> None:
    matrix = np.array([[0.0], [1.0], [10.0]])
    with pytest.raises(KMeansError, match="between 1"):
        fit(matrix, 4)

    result = fit(matrix, 2, max_iter=1, tolerance=0.0)
    assert result["n_iterations"] == 1
    assert len(result["centroid_movement_history"]) == 1


def test_empty_cluster_does_not_create_nan_centroid() -> None:
    result = fit(np.zeros((3, 2)), 3, initialization="random")

    assert np.isfinite(result["centroids"]).all()
    assert np.isfinite(result["sse_history"]).all()


def test_invalid_initialization_is_rejected() -> None:
    with pytest.raises(KMeansError, match="initialization"):
        fit(np.array([[1.0], [2.0]]), 1, initialization="other")
