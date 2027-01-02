"""Reusable preprocessing, TF-IDF, and custom K-Means workflow."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import euclidean_distances

from modules.cluster_labeling import label_clusters
from modules.embeddings import MODEL_NAME, embed_documents
from modules.kmeans import fit
from modules.preprocessing import preprocess_documents, preprocess_text
from modules.vectorizer import vectorize_documents


def cluster_documents(
    documents: Sequence[Mapping[str, Any]],
    k: int,
    *,
    initialization: str = "random",
    max_iter: int = 100,
    n_init: int = 10,
    representation: str = "tfidf",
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

    configured_stop_words = tuple(stop_words or ())
    processed = preprocess_documents(records, stop_words=configured_stop_words)
    original_texts = [
        " ".join(
            part
            for part in (str(record.get("title", "")), str(record.get("content", "")))
            if part.strip()
        )
        for record in records
    ]
    processed_texts = [
        " ".join(
            part
            for part in (
                preprocess_text(record.get("title"), stop_words=configured_stop_words),
                item["processed_content"],
            )
            if part
        )
        for record, item in zip(records, processed, strict=True)
    ]
    vectorized = vectorize_documents(
        processed_texts, min_df=min_df, max_df=max_df
    )
    if representation == "tfidf":
        matrix = vectorized["matrix"]
    elif representation == "sentence_embeddings":
        matrix = embed_documents(original_texts)
    else:
        raise ValueError("representation must be 'tfidf' or 'sentence_embeddings'.")
    if isinstance(n_init, bool) or not isinstance(n_init, int) or n_init < 1:
        raise ValueError("n_init must be a positive integer.")

    run_count = 1 if k == 1 else n_init
    seed_generator = np.random.default_rng(random_state)
    candidates = [
        fit(
            matrix,
            k,
            initialization=initialization,
            max_iter=max_iter,
            tolerance=tolerance,
            random_state=int(seed),
        )
        for seed in seed_generator.integers(0, np.iinfo(np.int32).max, size=run_count)
    ]
    result = min(candidates, key=lambda candidate: candidate["sse_history"][-1])
    labels = result["labels"]
    centroids = result["centroids"]
    distances = euclidean_distances(matrix, centroids, squared=True)
    explanation_matrix = vectorized["matrix"]
    explanation_centroids = np.vstack(
        [
            np.asarray(explanation_matrix[labels == cluster_index].mean(axis=0)).reshape(-1)
            if np.any(labels == cluster_index)
            else np.zeros(explanation_matrix.shape[1])
            for cluster_index in range(k)
        ]
    )
    cluster_labels = label_clusters(
        explanation_centroids, vectorized["feature_names"], max_terms=1
    )
    terms = vectorized["feature_names"]
    assignments = []
    for index, (identifier, cluster_index) in enumerate(
        zip(document_ids, labels, strict=True)
    ):
        cluster_index = int(cluster_index)
        assignment_margin: float | None = None
        supporting_terms: list[str] = []
        if k > 1:
            alternatives = distances[index].copy()
            assigned_distance = float(alternatives[cluster_index])
            alternatives[cluster_index] = np.inf
            competitor_index = int(np.argmin(alternatives))
            competitor_distance = float(np.sqrt(alternatives[competitor_index]))
            assigned_distance = float(np.sqrt(assigned_distance))
            assignment_margin = max(
                0.0,
                (competitor_distance - assigned_distance)
                / max(competitor_distance, np.finfo(float).eps),
            )

            row = explanation_matrix.getrow(index)
            if sparse.issparse(explanation_matrix):
                feature_indices = row.indices
                values = row.data
            else:
                feature_indices = np.flatnonzero(row)
                values = row[feature_indices]
            differences = (
                explanation_centroids[cluster_index, feature_indices]
                - explanation_centroids[competitor_index, feature_indices]
            )
            contributions = values * differences
            ranked = [
                (str(terms[feature_index]), float(contribution))
                for feature_index, contribution in zip(
                    feature_indices, contributions, strict=True
                )
                if contribution > 0
                and str(terms[feature_index]).casefold() not in ENGLISH_STOP_WORDS
            ]
            ranked.sort(key=lambda item: (-item[1], item[0]))
            supporting_terms = [term for term, _ in ranked[:3]]

        assignments.append(
            {
                "document_id": identifier,
                "cluster": cluster_index,
                "cluster_label": cluster_labels[cluster_index],
                "assignment_margin": assignment_margin,
                "supporting_terms": supporting_terms,
            }
        )
    categories = [record.get("category") for record in records]
    category_metrics = None
    if all(isinstance(category, str) and category.strip() for category in categories) and len(
        set(categories)
    ) > 1:
        category_metrics = {
            "adjusted_rand": float(adjusted_rand_score(categories, labels)),
            "normalized_mutual_info": float(normalized_mutual_info_score(categories, labels)),
        }

    return {
        **result,
        "n_initializations": run_count,
        "representation": representation,
        "embedding_model": MODEL_NAME if representation == "sentence_embeddings" else None,
        "document_ids": document_ids,
        "cluster_labels": cluster_labels,
        "assignments": assignments,
        "tfidf_matrix": explanation_matrix,
        "feature_names": vectorized["feature_names"],
        "vectorizer": vectorized["vectorizer"],
        "processed_documents": processed,
        "category_metrics": category_metrics,
    }
