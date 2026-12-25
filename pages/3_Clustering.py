"""Clustering page: configure and run the custom K-Means clustering pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from modules.app_state import (
    clustering_result,
    documents,
    init_session_state,
    record_experiment,
    set_clustering_result,
)
from modules.clustering_pipeline import ClusteringRunResult, run_clustering_pipeline
from modules.document_manager import dataset_summary
from modules.kmeans import INIT_FURTHEST, INIT_RANDOM
from modules.vectorizer import VectorizationError
from ui import preview
from ui.components import (
    empty_state,
    esc,
    head_row,
    notice,
    page_enter,
    panel_header,
    preview_notice,
    stats,
    tag,
)
from ui.navigation import preview_enabled

init_session_state()

_STEPS = (
    ("Place K starting centroids.", ""),
    ("Assign each document to its nearest centroid.", ""),
    ("Move each centroid to the mean of its documents.", ""),
    ("Repeat until no document changes cluster.", ""),
)


def _dataset_line(count: int, files: int) -> str:
    noun = "document" if count == 1 else "documents"
    file_noun = "source file" if files == 1 else "source files"
    return (
        f"{count} {noun} from {files} {file_noun}. Text is cleaned and weighted with "
        "TF-IDF before clustering."
    )


def _render_empty() -> None:
    with st.container(key="panel-empty-clustering"):
        empty_state(
            "Import documents before clustering",
            "K-Means needs at least as many documents as clusters.",
            icon_name="tune",
            dots=True,
        )
        with st.container(horizontal=True, horizontal_alignment="center"):
            if st.button(
                "Import documents",
                icon=":material/upload:",
                type="primary",
                key="clustering-import",
            ):
                st.switch_page("pages/2_Documents.py")


def _render_run_result(result: ClusteringRunResult) -> None:
    status_tag = (
        tag("Converged", "ok")
        if result.converged
        else tag("Reached iteration limit", "warn")
    )
    with st.container(key="panel-clustering-result"):
        panel_header("Latest clustering run", tag_html=status_tag)
        stats(
            [
                {
                    "label": "Clusters (K)",
                    "value": result.k,
                    "note": result.initialization,
                },
                {
                    "label": "Iterations",
                    "value": result.n_iterations,
                    "note": "converged" if result.converged else f"limit {result.max_iter}",
                },
                {
                    "label": "Final SSE",
                    "value": f"{result.final_sse:.4f}",
                    "note": f"started at {result.sse_history[0]:.4f}",
                },
                {
                    "label": "TF-IDF features",
                    "value": result.n_features,
                    "note": f"{result.n_documents} documents",
                },
            ]
        )

        rows: list[dict[str, Any]] = []
        for summary in result.cluster_summaries:
            keywords = ", ".join(term for term, _ in summary["top_keywords"]) or "—"
            rep_id = summary["representative_doc_id"] or "—"
            rep_title = summary["representative_title"] or "—"
            rows.append(
                {
                    "Cluster": summary["name"],
                    "Documents": summary["size"],
                    "Top keywords": keywords,
                    "Representative document": f"{rep_id} — {rep_title}"
                    if summary["representative_doc_id"]
                    else "—",
                }
            )

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True,
        )


def _render_setup(
    count: int,
    files: int,
    *,
    enabled: bool,
    sample: bool = False,
    stored_documents: list[dict[str, Any]] | None = None,
) -> None:
    main_column, side_column = st.columns([1, 0.42], gap="large")
    default_k = min(4, max(2, count))

    with main_column:
        with st.container(key="panel-dataset"):
            panel_header("Dataset")
            st.html(
                f'<p class="muted">{esc(_dataset_line(count, files))}</p>'
            )

        with st.container(key="panel-k"):
            panel_header("Number of clusters (K)")
            k = st.slider(
                "Number of clusters (K)",
                2,
                8,
                default_k,
                disabled=not enabled,
                label_visibility="collapsed",
                key="clustering-k",
            )
            st.caption(
                "How many topic groups to create. Too few mixes topics together; "
                "too many splits one topic apart. Range is 2 to 8."
            )

        init_column, iterations_column = st.columns(2, gap="medium")
        with init_column:
            with st.container(key="panel-init"):
                initialization = st.selectbox(
                    "Initialization",
                    [INIT_FURTHEST, INIT_RANDOM],
                    disabled=not enabled,
                    key="clustering-init",
                )
                st.caption(
                    "Furthest-Document spreads the first centroids out. "
                    "Random picks documents at random."
                )
        with iterations_column:
            with st.container(key="panel-iterations"):
                iterations = st.number_input(
                    "Maximum iterations",
                    min_value=1,
                    max_value=500,
                    value=100,
                    step=10,
                    disabled=not enabled,
                    key="clustering-iterations",
                )
                st.caption(
                    "Stops the run at this limit if assignments are still changing."
                )

    validation_error: str | None = None
    if not sample:
        if count < 2:
            validation_error = "Import at least 2 documents before running clustering."
        elif k > count:
            validation_error = (
                f"Cannot create {k} clusters from {count} documents. "
                f"Choose K <= {count} or import more documents."
            )

    with side_column:
        with st.container(key="panel-run"):
            panel_header("Run summary")
            st.html(
                '<dl class="summary">'
                f"<dt>Documents</dt><dd>{count}</dd>"
                f"<dt>Clusters</dt><dd>{k}</dd>"
                f"<dt>Start</dt><dd>{esc(initialization)}</dd>"
                f"<dt>Iteration limit</dt><dd>{int(iterations)}</dd>"
                "</dl>"
            )

            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=999_999,
                value=42,
                step=1,
                disabled=not enabled or sample,
                key="clustering-seed",
                help="Controls repeatable centroid initialization.",
            )

            can_run = enabled and not sample and validation_error is None
            run_clicked = st.button(
                "Run clustering",
                icon=":material/play_arrow:",
                type="primary",
                disabled=not can_run,
                width="stretch",
                key="clustering-run",
            )

            if sample:
                st.caption("Preview only — no run is executed.")
                if st.button(
                    "View sample result",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    key="clustering-see-result",
                ):
                    st.switch_page("pages/4_Visualization.py")
            elif validation_error:
                st.warning(validation_error)
            else:
                st.caption("Runs preprocessing, TF-IDF, and custom NumPy K-Means.")

            if run_clicked and stored_documents is not None:
                try:
                    result = run_clustering_pipeline(
                        stored_documents,
                        k=int(k),
                        initialization=initialization,
                        max_iter=int(iterations),
                        random_state=int(seed),
                    )
                except (ValueError, VectorizationError) as exc:
                    st.error(str(exc))
                else:
                    set_clustering_result(result)
                    record_experiment(result)
                    st.success(
                        f"Clustering finished in {result.n_iterations} "
                        f"iteration{'s' if result.n_iterations != 1 else ''} "
                        f"(SSE = {result.final_sse:.4f})."
                    )

        with st.container(key="panel-how"):
            panel_header("How a run works")
            st.html(
                '<ol class="steps">'
                + "".join(
                    f"<li><b>{index}</b><span>{esc(text)}</span></li>"
                    for index, (text, _) in enumerate(_STEPS, start=1)
                )
                + "</ol>"
            )

    if not sample:
        latest = clustering_result()
        if isinstance(latest, ClusteringRunResult):
            _render_run_result(latest)


def render() -> None:
    """Render the Clustering page."""
    with page_enter("clustering"):
        head_row(
            "Set up an experiment",
            "Each run splits the collection into K groups of similar documents.",
        )

        if preview_enabled():
            preview_notice("The K-Means engine is not used in Design preview mode.")
            sample = preview.summary()
            _render_setup(sample["documents"], sample["files"], enabled=True, sample=True)
        else:
            stored = documents()
            if not stored:
                _render_empty()
            else:
                summary = dataset_summary(stored)
                if summary["documents"] < 2:
                    notice(
                        "More documents needed",
                        "Add at least 2 documents on the Documents page before running K-Means.",
                    )
                _render_setup(
                    summary["documents"],
                    summary["files"],
                    enabled=summary["documents"] >= 2,
                    stored_documents=stored,
                )


render()
