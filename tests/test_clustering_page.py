"""Smoke tests for Streamlit Clustering page integration."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from modules.app_state import CLUSTERING_RESULT_KEY, DOCUMENTS_KEY, EXPERIMENT_HISTORY_KEY
from modules.clustering_pipeline import ClusteringRunResult
from modules.document_manager import parse_headlines

_CLUSTERING_PAGE = Path(__file__).resolve().parent.parent / "pages" / "3_Clustering.py"


def test_clustering_page_runs_real_pipeline_and_stores_result() -> None:
    docs = parse_headlines(
        "\n".join(
            [
                "Football team wins championship tournament match",
                "Basketball team wins championship tournament final",
                "Tennis player wins championship tournament match",
                "Stock market bank earnings report boosts investors",
                "Central bank stock market earnings report rises",
                "Investors stock market bank bond yields report",
            ]
        )
    )

    at = AppTest.from_file(_CLUSTERING_PAGE, default_timeout=15)
    at.session_state[DOCUMENTS_KEY] = docs
    at.run()

    assert not at.exception
    assert at.session_state[CLUSTERING_RESULT_KEY] is None

    # Set K = 2 and trigger a real clustering run.
    at.slider(key="clustering-k").set_value(2)
    at.button(key="clustering-run").click().run()

    assert not at.exception
    result = at.session_state[CLUSTERING_RESULT_KEY]
    assert isinstance(result, ClusteringRunResult)
    assert result.k == 2
    assert result.n_documents == 6
    assert result.converged is True
    assert len(at.session_state[EXPERIMENT_HISTORY_KEY]) == 1
    assert at.session_state[EXPERIMENT_HISTORY_KEY][0]["k"] == 2
