import numpy as np
import pytest
from scipy import sparse

from modules.vectorizer import VectorizationError, cosine_similarities, vectorize_documents


def test_tfidf_is_sparse_and_preserves_document_order() -> None:
    result = vectorize_documents(["apple orchard", "banana market", "apple fruit"])

    assert sparse.isspmatrix_csr(result["matrix"])
    assert result["matrix"].shape == (3, len(result["feature_names"]))
    assert "apple" in result["feature_names"]
    assert result["matrix"][0, list(result["feature_names"]).index("apple")] > 0
    assert result["matrix"][1, list(result["feature_names"]).index("apple")] == 0


def test_empty_vocabulary_has_clear_error() -> None:
    with pytest.raises(VectorizationError, match="No terms remain"):
        vectorize_documents(["", "   "])


def test_cosine_similarity_for_selected_rows() -> None:
    matrix = vectorize_documents(["apple fruit", "apple fruit", "banana"])["matrix"]

    similarities = cosine_similarities(matrix, 0, [0, 1, 2])

    np.testing.assert_allclose(similarities, [1.0, 1.0, 0.0])
