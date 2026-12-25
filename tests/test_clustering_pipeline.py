import pytest

from modules.clustering_pipeline import cluster_documents
from modules.vectorizer import VectorizationError


@pytest.fixture
def documents():
    return [
        {"id": "DOC-1", "title": "Apples", "content": "apple orchard fruit", "category": "red"},
        {"id": "DOC-2", "title": "Fruit", "content": "apple fruit harvest", "category": "blue"},
        {"id": "DOC-3", "title": "Space", "content": "rocket orbit planet", "category": "red"},
        {"id": "DOC-4", "title": "Orbit", "content": "planet rocket launch", "category": "blue"},
    ]


@pytest.mark.parametrize("initialization", ["random", "furthest_document"])
def test_pipeline_keeps_ids_and_labels_aligned(documents, initialization):
    result = cluster_documents(documents, 2, initialization=initialization, random_state=11)

    assert result["document_ids"] == [record["id"] for record in documents]
    assert [row["document_id"] for row in result["assignments"]] == result["document_ids"]
    assert [row["cluster"] for row in result["assignments"]] == result["labels"].tolist()
    assert len(result["cluster_labels"]) == 2
    assert all(
        row["cluster_label"] == result["cluster_labels"][row["cluster"]]
        for row in result["assignments"]
    )
    assert "red" not in result["feature_names"]
    assert len(result["processed_documents"]) == len(documents)


def test_pipeline_rejects_invalid_k(documents):
    with pytest.raises(ValueError, match="k must"):
        cluster_documents(documents, 5)


def test_pipeline_keeps_empty_record_and_reports_all_empty_input():
    documents = [
        {"id": "DOC-1", "title": "", "content": ""},
        {"id": "DOC-2", "title": "Valid", "content": "unique word"},
    ]
    result = cluster_documents(documents, 1)
    assert result["document_ids"] == ["DOC-1", "DOC-2"]
    assert result["labels"].shape == (2,)

    with pytest.raises(VectorizationError):
        cluster_documents([{"id": "DOC-1", "content": ""}], 1)
