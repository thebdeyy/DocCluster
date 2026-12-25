from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_clustering_page_shows_topic_labels_without_run_metrics():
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
    app.session_state["clustering-k"] = 2
    app.run()
    app.button[0].click().run()

    assert len(app.dataframe) == 1
    displayed = app.dataframe[0].value
    assert "Topic" in displayed.columns
    assert displayed["Topic"].str.startswith("Topic ").all()
    assert not app.metric
