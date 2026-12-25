import numpy as np
import pytest

from modules.cluster_labeling import label_clusters


def test_labels_use_top_three_centroid_terms_and_break_ties_alphabetically():
    centroids = np.array([[0.8, 0.5, 0.5, 0.2, 0.0]])

    labels = label_clusters(centroids, ["zebra", "pear", "apple", "orchard", "unused"])

    assert labels == ["Topic 1 — zebra · apple · pear"]


def test_labels_use_fewer_terms_and_fallback_for_zero_centroid():
    centroids = np.array([[0.4, 0.0], [0.0, 0.0]])

    labels = label_clusters(centroids, ["policy", "school"])

    assert labels == ["Topic 1 — policy", "Topic 2"]


def test_common_english_stop_words_are_not_used_as_topic_terms():
    centroids = np.array([[0.8, 0.7, 0.6, 0.5]])

    labels = label_clusters(centroids, ["the", "and", "energy", "solar"])

    assert labels == ["Topic 1 — energy · solar"]


def test_label_clusters_validates_dimensions_and_term_count():
    with pytest.raises(ValueError, match="matching feature dimensions"):
        label_clusters(np.ones((1, 2)), ["only-one"])
    with pytest.raises(ValueError, match="max_terms"):
        label_clusters(np.ones((1, 1)), ["term"], max_terms=0)
