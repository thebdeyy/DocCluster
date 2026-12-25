"""End-to-end core ML clustering pipeline for DocCluster.

Connects normalized document records from ``modules.document_manager`` through
``modules.preprocessing``, ``modules.vectorizer`` (TF-IDF), and
``modules.kmeans`` (custom NumPy K-Means) while preserving document IDs and
strict row-to-document alignment.

This module has no Streamlit dependency so it can be tested and invoked
directly from both unit tests and Streamlit pages.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from modules.kmeans import INIT_FURTHEST, KMeansResult, fit as fit_kmeans
from modules.preprocessing import preprocess_documents
from modules.vectorizer import VectorizationResult, vectorize_documents


@dataclass(frozen=True)
class ClusteringRunResult:
    """Structured result of a real clustering run consumed by the UI and tests."""

    k: int
    initialization: str
    max_iter: int
    tolerance: float
    random_state: int | None
    document_ids: list[str]
    documents: list[dict[str, Any]]
    processed_texts: list[str]
    vectorization: VectorizationResult
    kmeans: KMeansResult
    cluster_summaries: list[dict[str, Any]]

    @property
    def labels(self) -> np.ndarray:
        return self.kmeans.labels

    @property
    def centroids(self) -> np.ndarray:
        return self.kmeans.centroids

    @property
    def sse_history(self) -> list[float]:
        return self.kmeans.sse_history

    @property
    def final_sse(self) -> float:
        return self.kmeans.final_sse

    @property
    def n_iterations(self) -> int:
        return self.kmeans.n_iterations

    @property
    def converged(self) -> bool:
        return self.kmeans.converged

    @property
    def n_documents(self) -> int:
        return len(self.document_ids)

    @property
    def n_features(self) -> int:
        return self.vectorization.n_features


def _extract_top_keywords(
    centroid: np.ndarray,
    feature_names: Sequence[str],
    top_n: int,
) -> list[tuple[str, float]]:
    """Return up to ``top_n`` positive-weight TF-IDF terms for one centroid."""
    if top_n <= 0 or centroid.size == 0:
        return []
    positive = np.flatnonzero(centroid > 0.0)
    if positive.size == 0:
        return []
    order = positive[np.argsort(centroid[positive])[::-1][:top_n]]
    return [(str(feature_names[int(idx)]), float(centroid[int(idx)])) for idx in order]


def _build_cluster_summaries(
    clustered_docs: Sequence[dict[str, Any]],
    kmeans_result: KMeansResult,
    feature_names: Sequence[str],
    *,
    top_n_keywords: int = 6,
) -> list[dict[str, Any]]:
    """Build per-cluster counts, top centroid keywords, and representative docs."""
    summaries: list[dict[str, Any]] = []
    for cluster_id in range(kmeans_result.k):
        member_indices = np.flatnonzero(kmeans_result.labels == cluster_id)
        keywords = _extract_top_keywords(
            kmeans_result.centroids[cluster_id],
            feature_names,
            top_n_keywords,
        )

        representative_doc_id: str | None = None
        representative_title = ""
        if member_indices.size > 0:
            best_local = int(np.argmin(kmeans_result.distances[member_indices]))
            rep_idx = int(member_indices[best_local])
            rep_doc = clustered_docs[rep_idx]
            representative_doc_id = str(rep_doc["id"])
            representative_title = str(rep_doc.get("title", ""))

        summaries.append(
            {
                "cluster_id": cluster_id,
                "name": f"Cluster {cluster_id + 1}",
                "size": int(member_indices.size),
                "top_keywords": keywords,
                "representative_doc_id": representative_doc_id,
                "representative_title": representative_title,
            }
        )
    return summaries


def run_clustering_pipeline(
    records: Sequence[dict[str, Any]],
    *,
    k: int,
    initialization: str = INIT_FURTHEST,
    max_iter: int = 100,
    tolerance: float = 1e-4,
    random_state: int | None = 42,
    include_title: bool = False,
    max_features: int | None = None,
    top_n_keywords: int = 6,
) -> ClusteringRunResult:
    """Run preprocessing, TF-IDF vectorization, and custom K-Means on ``records``.

    ``category`` metadata is never used as a feature; it is preserved on the
    returned document copies for optional downstream evaluation.
    """
    if not records:
        raise ValueError("At least one document is required to run clustering.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("Number of clusters (K) must be an integer.")
    if k < 1:
        raise ValueError(f"Number of clusters (K) must be at least 1; got {k}.")
    if k > len(records):
        raise ValueError(
            f"Cannot create {k} clusters from {len(records)} document"
            f"{'' if len(records) == 1 else 's'}. Add more documents or choose a smaller K."
        )

    processed_records = preprocess_documents(records, include_title=include_title)
    document_ids = [
        str(record.get("id", f"DOC-{index + 1:04d}"))
        for index, record in enumerate(processed_records)
    ]
    processed_texts = [str(record["processed_text"]) for record in processed_records]

    vectorization = vectorize_documents(
        processed_texts,
        max_features=max_features,
    )

    kmeans_result = fit_kmeans(
        vectorization.matrix,
        k=int(k),
        initialization=initialization,
        max_iter=max_iter,
        tolerance=tolerance,
        random_state=random_state,
    )

    clustered_docs: list[dict[str, Any]] = []
    for idx, record in enumerate(processed_records):
        enriched = dict(record)
        enriched["id"] = document_ids[idx]
        enriched["cluster"] = int(kmeans_result.labels[idx])
        enriched["distance"] = float(kmeans_result.distances[idx])
        clustered_docs.append(enriched)

    cluster_summaries = _build_cluster_summaries(
        clustered_docs,
        kmeans_result,
        vectorization.feature_names,
        top_n_keywords=top_n_keywords,
    )

    return ClusteringRunResult(
        k=int(k),
        initialization=kmeans_result.initialization,
        max_iter=int(max_iter),
        tolerance=float(tolerance),
        random_state=random_state,
        document_ids=document_ids,
        documents=clustered_docs,
        processed_texts=processed_texts,
        vectorization=vectorization,
        kmeans=kmeans_result,
        cluster_summaries=cluster_summaries,
    )
