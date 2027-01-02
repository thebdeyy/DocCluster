from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("k", [2, 3])
def test_clustering_page_groups_documents_by_selected_k_without_run_metrics(k):
    page_path = Path(__file__).resolve().parents[1] / "pages" / "3_Clustering.py"
    app = AppTest.from_file(page_path, default_timeout=15)
    app.session_state["documents"] = [
        {
            "id": "DOC-0001",
            "title": "Apple orchard",
            "content": "apple orchard fruit harvest",
            "source": "articles.txt",
            "category": None,
        },
        {
            "id": "DOC-0002",
            "title": "Fruit harvest",
            "content": "apple fruit harvest orchard",
            "source": "articles.txt",
            "category": None,
        },
        {
            "id": "DOC-0003",
            "title": "Rocket orbit",
            "content": "rocket orbit planet launch",
            "source": "articles.txt",
            "category": None,
        },
        {
            "id": "DOC-0004",
            "title": "Planet launch",
            "content": "planet rocket launch orbit",
            "source": "articles.txt",
            "category": None,
        },
    ]
    app.session_state["clustering-k"] = k
    app.run()
    app.button[0].click().run()

    assert len(app.dataframe) == k
    displayed_titles = []
    for table in app.dataframe:
        displayed = table.value
        assert list(displayed.columns) == ["Title", "Source", "Category", "Preview"]
        displayed_titles.extend(displayed["Title"].tolist())
    assert sorted(displayed_titles) == [
        "Apple orchard",
        "Fruit harvest",
        "Planet launch",
        "Rocket orbit",
    ]
    assert not app.metric
