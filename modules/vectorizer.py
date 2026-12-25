"""TF-IDF vectorization and separate cosine similarity helpers for DocCluster.

This module uses scikit-learn's ``TfidfVectorizer`` to convert preprocessed
documents into a sparse TF-IDF document-term matrix while keeping strict
row-to-document alignment and exposing feature names for keyword extraction.

Note on similarity vs. distance:
- K-Means clustering in ``modules/kmeans.py`` uses **Euclidean distance**.
- ``cosine_similarity`` in this module is a separate similarity utility for
  retrieval or document comparison and is not used for K-Means assignment.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


class VectorizationError(ValueError):
    """Raised when documents cannot be converted into a non-empty TF-IDF matrix."""


@dataclass(frozen=True)
class VectorizationResult:
    """Structured output of TF-IDF document vectorization."""

    matrix: sparse.csr_matrix
    feature_names: list[str]
    vectorizer: TfidfVectorizer

    @property
    def n_documents(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.matrix.shape[1])


def vectorize_documents(
    texts: Sequence[str],
    *,
    max_features: int | None = None,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    ngram_range: tuple[int, int] = (1, 1),
    stop_words: str | Sequence[str] | None = "english",
    sublinear_tf: bool = False,
    fallback_without_stopwords: bool = True,
) -> VectorizationResult:
    """Vectorize an ordered sequence of texts into a sparse CSR TF-IDF matrix.

    Parameters
    ----------
    texts:
        Ordered document strings (typically produced by ``modules.preprocessing``).
        Row ``i`` of the returned matrix always corresponds to ``texts[i]``.
    max_features:
        Optional cap on vocabulary size.
    min_df, max_df:
        Document frequency thresholds forwarded to ``TfidfVectorizer``.
    ngram_range:
        Inclusive ``(min_n, max_n)`` n-gram range.
    stop_words:
        Stopword setting passed to ``TfidfVectorizer`` (default ``"english"``).
    sublinear_tf:
        Whether to apply sublinear term-frequency scaling (``1 + log(tf)``).
    fallback_without_stopwords:
        If ``True`` and ``stop_words`` removes every token in the corpus,
        retry once with ``stop_words=None`` before raising ``VectorizationError``.
    """
    if not texts:
        raise VectorizationError("Cannot vectorize an empty document list.")

    normalized_texts = ["" if text is None else str(text) for text in texts]
    if not any(text.strip() for text in normalized_texts):
        raise VectorizationError(
            "All documents are empty after preprocessing; cannot build a TF-IDF vocabulary."
        )

    def _fit(active_stop_words: str | Sequence[str] | None) -> VectorizationResult:
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words=active_stop_words,
            sublinear_tf=sublinear_tf,
            dtype=np.float64,
        )
        raw_matrix = vectorizer.fit_transform(normalized_texts)
        matrix = sparse.csr_matrix(raw_matrix, dtype=np.float64)
        feature_names = [str(name) for name in vectorizer.get_feature_names_out()]
        if matrix.shape[1] == 0 or not feature_names:
            raise VectorizationError(
                "TF-IDF produced an empty vocabulary. Check document content or frequency filters."
            )
        return VectorizationResult(
            matrix=matrix,
            feature_names=feature_names,
            vectorizer=vectorizer,
        )

    try:
        return _fit(stop_words)
    except ValueError as exc:
        if fallback_without_stopwords and stop_words is not None:
            try:
                return _fit(None)
            except ValueError as retry_exc:
                raise VectorizationError(
                    f"Unable to build TF-IDF vocabulary: {retry_exc}"
                ) from retry_exc
        raise VectorizationError(f"Unable to build TF-IDF vocabulary: {exc}") from exc


def cosine_similarity(
    vector_a: np.ndarray | sparse.spmatrix,
    vector_b: np.ndarray | sparse.spmatrix,
) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two document vectors.

    This is a standalone similarity function (separate from the Euclidean
    distance used inside custom K-Means). Returns ``0.0`` if either vector has
    zero L2 norm.
    """
    a = np.asarray(vector_a.toarray() if sparse.issparse(vector_a) else vector_a, dtype=np.float64).ravel()
    b = np.asarray(vector_b.toarray() if sparse.issparse(vector_b) else vector_b, dtype=np.float64).ravel()

    if a.shape != b.shape:
        raise ValueError(f"Vector shapes do not match: {a.shape} vs {b.shape}.")

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(similarity, -1.0, 1.0))
