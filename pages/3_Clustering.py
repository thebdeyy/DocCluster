"""Run the custom K-Means pipeline on the current document collection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.app_state import CLUSTERING_RESULT_KEY, documents, init_session_state
from modules.clustering_pipeline import cluster_documents
from modules.document_manager import dataset_summary
from ui.components import (
    empty_state,
    esc,
    head_row,
    page_enter,
    panel_header,
    steps,
)

init_session_state()

_STEPS = (
    ("Place K starting centroids.", ""),
    ("Assign each document to its nearest centroid.", ""),
    ("Move each centroid to the mean of its documents.", ""),
    ("Repeat until centroid movement is small or the limit is reached.", ""),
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


def _render_setup(
    count: int,
    files: int,
    *,
    enabled: bool,
) -> None:
    main_column, side_column = st.columns([1, 0.42], gap="large")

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
                1,
                min(8, max(count, 1)),
                min(4, max(count, 1)),
                disabled=not enabled,
                label_visibility="collapsed",
                key="clustering-k",
            )
            st.caption(
                "How many topic groups to create. Too few mixes topics together; "
                f"too many splits one topic apart. Range is 1 to {min(8, count)}."
            )

        init_column, iterations_column = st.columns(2, gap="medium")
        with init_column:
            with st.container(key="panel-init"):
                initialization = st.selectbox(
                    "Initialization",
                    ["Furthest-Document", "Random"],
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
                    "Stops the run at this limit if centroids have not settled."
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
            run_clicked = st.button(
                "Run clustering",
                icon=":material/play_arrow:",
                type="primary",
                disabled=not enabled,
                width="stretch",
                key="clustering-run",
            )
            st.caption("Runs custom K-Means on the imported document text.")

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

    if run_clicked:
        try:
            with st.spinner("Preprocessing documents and fitting custom K-Means…"):
                result = cluster_documents(
                    documents(),
                    int(k),
                    initialization=initialization,
                    max_iter=int(iterations),
                )
            result["document_signature"] = tuple(
                (record.get("id"), record.get("content")) for record in documents()
            )
            st.session_state[CLUSTERING_RESULT_KEY] = result
            st.success("Clustering completed on the current document collection.")
        except (ValueError, TypeError) as exc:
            st.error(f"Could not run clustering: {exc}")

    result = st.session_state.get(CLUSTERING_RESULT_KEY)
    current_signature = tuple((record.get("id"), record.get("content")) for record in documents())
    if result and result.get("document_signature") == current_signature:
        st.markdown(f"### {len(result['cluster_labels'])} topic groups")
        by_id = {record["id"]: record for record in documents()}
        assignments_by_cluster = {
            cluster_index: [] for cluster_index in range(len(result["cluster_labels"]))
        }
        for assignment in result["assignments"]:
            assignments_by_cluster[assignment["cluster"]].append(assignment)

        for cluster_index, topic_label in enumerate(result["cluster_labels"]):
            group = assignments_by_cluster[cluster_index]
            with st.expander(
                f"{topic_label} · {len(group)} documents",
                expanded=True,
            ):
                rows = [
                    {
                        "Document ID": assignment["document_id"],
                        "Title": by_id[assignment["document_id"]].get(
                            "title", "Untitled document"
                        ),
                    }
                    for assignment in group
                ]
                st.dataframe(
                    pd.DataFrame(rows, columns=["Document ID", "Title"]),
                    hide_index=True,
                    width="stretch",
                )


def render() -> None:
    """Render the Clustering page."""
    with page_enter("clustering"):
        head_row(
            "Set up an experiment",
            "Each run splits the collection into K groups of similar documents.",
        )

        stored = documents()
        if not stored:
            _render_empty()
        else:
            summary = dataset_summary(stored)
            _render_setup(summary["documents"], summary["files"], enabled=True)


render()
