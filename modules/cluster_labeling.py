"""Create short, keyword-based labels from fitted cluster centroids."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def label_clusters(
    centroids: np.ndarray,
    feature_names: Sequence[str],
    *,
    max_terms: int = 3,
) -> list[str]:
    """Label each centroid with its highest-weight TF-IDF terms.

    Common English stop words are omitted from the label only; they remain in
    the TF-IDF matrix used for clustering. Ties are alphabetical. A centroid
    with no remaining terms falls back to its numbered topic name.
    """
    values = np.asarray(centroids, dtype=float)
    terms = np.asarray(feature_names, dtype=str)
    if values.ndim != 2 or values.shape[1] != len(terms):
        raise ValueError("centroids and feature_names must have matching feature dimensions.")
    if isinstance(max_terms, bool) or not isinstance(max_terms, int) or max_terms < 1:
        raise ValueError("max_terms must be a positive integer.")

    labels: list[str] = []
    for cluster_index, centroid in enumerate(values):
        indices = [
            index
            for index, weight in enumerate(centroid)
            if weight > 0 and terms[index].casefold() not in ENGLISH_STOP_WORDS
        ]
        indices.sort(key=lambda index: (-centroid[index], terms[index]))
        keywords = [str(terms[index]) for index in indices[:max_terms]]
        topic = f"Topic {cluster_index + 1}"
        labels.append(f"{topic} — {' · '.join(keywords)}" if keywords else topic)
    return labels
