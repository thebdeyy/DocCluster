"""Reusable preprocessing, TF-IDF, and custom K-Means workflow."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from modules.cluster_labeling import label_clusters
from modules.kmeans import fit
from modules.preprocessing import preprocess_documents
from modules.vectorizer import vectorize_documents


def cluster_documents(
    documents: Sequence[Mapping[str, Any]],
    k: int,
    *,
    initialization: str = "random",
    max_iter: int = 100,
    tolerance: float = 1e-4,
    random_state: int | None = 42,
    stop_words: Iterable[str] | None = None,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
) -> dict[str, Any]:
    """Cluster normalized records and keep every output aligned to input order."""
    if not documents:
        raise ValueError("Add documents before running clustering.")
    records = [dict(document) for document in documents]
    document_ids = [record.get("id") for record in records]
    if any(not isinstance(identifier, str) or not identifier for identifier in document_ids):
        raise ValueError("Every document must have a non-empty string id.")
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Document ids must be unique before clustering.")

    processed = preprocess_documents(records, stop_words=stop_words)
    vectorized = vectorize_documents(
        [record["processed_content"] for record in processed], min_df=min_df, max_df=max_df
    )
    result = fit(
        vectorized["matrix"],
        k,
        initialization=initialization,
        max_iter=max_iter,
        tolerance=tolerance,
        random_state=random_state,
    )
    labels = result["labels"]
    cluster_labels = label_clusters(result["centroids"], vectorized["feature_names"])
    return {
        **result,
        "document_ids": document_ids,
        "cluster_labels": cluster_labels,
        "assignments": [
            {
                "document_id": identifier,
                "cluster": int(label),
                "cluster_label": cluster_labels[int(label)],
            }
            for identifier, label in zip(document_ids, labels, strict=True)
        ],
        "tfidf_matrix": vectorized["matrix"],
        "feature_names": vectorized["feature_names"],
        "vectorizer": vectorized["vectorizer"],
        "processed_documents": processed,
    }
