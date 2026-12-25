"""Unit tests for modules.vectorizer."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from modules.vectorizer import (
    VectorizationError,
    VectorizationResult,
    cosine_similarity,
    vectorize_documents,
)


class TestVectorizeDocuments:
    def test_produces_sparse_csr_matrix_aligned_with_documents(self) -> None:
        texts = [
            "stock market rally earnings report",
            "football team wins championship match",
            "artificial intelligence neural network model",
        ]
        result = vectorize_documents(texts)

        assert isinstance(result, VectorizationResult)
        assert sparse.isspmatrix_csr(result.matrix)
        assert result.n_documents == 3
        assert result.matrix.shape[0] == len(texts)
        assert result.n_features == len(result.feature_names)
        assert result.n_features > 0
        assert "market" in result.feature_names
        assert "football" in result.feature_names

        # Check row-to-document alignment: row 0 should have non-zero weight for "market"
        # and zero weight for "football".
        market_idx = result.feature_names.index("market")
        football_idx = result.feature_names.index("football")
        assert result.matrix[0, market_idx] > 0.0
        assert result.matrix[0, football_idx] == 0.0
        assert result.matrix[1, football_idx] > 0.0

    def test_preserves_alignment_when_one_document_is_empty(self) -> None:
        texts = ["quantum computing research", "", "solar energy battery storage"]
        result = vectorize_documents(texts)

        assert result.matrix.shape[0] == 3
        assert result.matrix[1].nnz == 0
        assert result.matrix[0].nnz > 0
        assert result.matrix[2].nnz > 0

    def test_raises_on_empty_input_list(self) -> None:
        with pytest.raises(VectorizationError, match="empty"):
            vectorize_documents([])

    def test_raises_on_all_empty_texts(self) -> None:
        with pytest.raises(VectorizationError, match="empty"):
            vectorize_documents(["", "   ", "\t"])

    def test_falls_back_when_all_tokens_are_stopwords(self) -> None:
        texts = ["the and of", "is to in"]
        result = vectorize_documents(texts, stop_words="english", fallback_without_stopwords=True)
        assert result.n_documents == 2
        assert result.n_features > 0

    def test_raises_when_stopwords_empty_vocabulary_and_fallback_disabled(self) -> None:
        with pytest.raises(VectorizationError):
            vectorize_documents(
                ["the and of", "is to in"],
                stop_words="english",
                fallback_without_stopwords=False,
            )


class TestCosineSimilarity:
    def test_identical_orthogonal_and_zero_vectors(self) -> None:
        v1 = np.array([1.0, 2.0, 0.0])
        v2 = np.array([2.0, 4.0, 0.0])
        v3 = np.array([0.0, 0.0, 5.0])
        zero = np.zeros(3)

        assert cosine_similarity(v1, v2) == pytest.approx(1.0)
        assert cosine_similarity(v1, v3) == pytest.approx(0.0)
        assert cosine_similarity(v1, zero) == 0.0

    def test_supports_sparse_row_vectors(self) -> None:
        result = vectorize_documents(["alpha beta gamma", "alpha beta delta"])
        sim = cosine_similarity(result.matrix[0], result.matrix[1])
        assert 0.0 < sim < 1.0
        assert cosine_similarity(result.matrix[0], result.matrix[0]) == pytest.approx(1.0)
