"""Run the custom K-Means pipeline on the current document collection."""

from __future__ import annotations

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
from ui.documents import render_details, render_table

init_session_state()

_STEPS = (
    ("Place K starting centroids.", ""),
    ("Assign each document to its nearest centroid.", ""),
    ("Move each centroid to the mean of its documents.", ""),
    ("Repeat until centroid movement is small or the limit is reached.", ""),
)
_CLUSTER_DETAILS_ID_KEY = "clustering_details_document_id"
_CLUSTER_DETAILS_OPEN_KEY = "clustering_details_open"
_CLUSTER_TABLE_EPOCH_KEY = "clustering_table_epoch"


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

        with st.container(key="panel-representation"):
            panel_header("Text representation")
            representation_label = st.selectbox(
                "Text representation",
                ["TF-IDF words + phrases", "Sentence embeddings"],
                key="clustering-representation",
                label_visibility="collapsed",
            )
            representation = (
                "sentence_embeddings"
                if representation_label == "Sentence embeddings"
                else "tfidf"
            )
            st.caption(
                "TF-IDF compares words and two-word phrases. Sentence embeddings compare "
                "meaning across languages and may download a model the first time they run."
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
                f"<dt>Text</dt><dd>{esc(representation_label)}</dd>"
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
            st.caption(
                "Runs multiple custom K-Means starts and keeps the lowest-SSE result."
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

    if run_clicked:
        try:
            with st.spinner("Preprocessing documents and comparing multiple K-Means starts…"):
                result = cluster_documents(
                    documents(),
                    int(k),
                    initialization=initialization,
                    max_iter=int(iterations),
                    representation=representation,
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
        category_metrics = result.get("category_metrics")
        if category_metrics:
            st.caption(
                "Agreement with supplied categories — "
                f"Adjusted Rand: {category_metrics['adjusted_rand']:.3f}; "
                "Normalized Mutual Information: "
                f"{category_metrics['normalized_mutual_info']:.3f}. "
                "Higher scores mean closer agreement with the category labels."
            )
        topic_count = len(result["cluster_labels"])
        topic_noun = "topic" if topic_count == 1 else "topics"
        st.markdown(f"### {topic_count} {topic_noun}")
        st.markdown("\n".join(f"- {label}" for label in result["cluster_labels"]))
        by_id = {record["id"]: record for record in documents()}
        assignments_by_cluster = {
            cluster_index: [] for cluster_index in range(len(result["cluster_labels"]))
        }
        assignment_by_document_id: dict[str, dict] = {}
        for assignment in result["assignments"]:
            assignments_by_cluster[assignment["cluster"]].append(assignment)
            assignment_by_document_id[assignment["document_id"]] = assignment

        for cluster_index, topic_label in enumerate(result["cluster_labels"]):
            group = assignments_by_cluster[cluster_index]
            panel_header(topic_label, note=f"{len(group)} documents")
            group_documents = [
                by_id[assignment["document_id"]] for assignment in group
            ]
            selected_id = render_table(
                group_documents,
                key=(
                    f"cluster-documents-{cluster_index}-"
                    f"{st.session_state.get(_CLUSTER_TABLE_EPOCH_KEY, 0)}"
                ),
            )
            if selected_id:
                st.session_state[_CLUSTER_DETAILS_ID_KEY] = selected_id
                st.session_state[_CLUSTER_DETAILS_OPEN_KEY] = True

        if st.session_state.get(_CLUSTER_DETAILS_OPEN_KEY):
            selected_id = st.session_state.get(_CLUSTER_DETAILS_ID_KEY)
            selected_document = by_id.get(selected_id)
            if selected_document is not None:
                _document_dialog(selected_document, assignment_by_document_id[selected_id])
            else:
                _close_document_dialog()


def _close_document_dialog() -> None:
    st.session_state[_CLUSTER_DETAILS_OPEN_KEY] = False
    st.session_state[_CLUSTER_DETAILS_ID_KEY] = None
    st.session_state[_CLUSTER_TABLE_EPOCH_KEY] = (
        st.session_state.get(_CLUSTER_TABLE_EPOCH_KEY, 0) + 1
    )


@st.dialog("Document details", width="large", on_dismiss=_close_document_dialog)
def _document_dialog(document: dict, assignment: dict) -> None:
    st.html(f'<h2 class="dialog-title">{esc(document["title"])}</h2>')
    margin = assignment["assignment_margin"]
    if margin is None:
        st.caption("Assignment margin is unavailable with only one topic.")
    else:
        st.caption(
            f"Cluster distance margin: {margin:.0%}. A larger margin means this "
            "document is closer to its assigned topic than to the next closest topic."
        )
        st.caption("Highlighted words support this topic over the closest alternative.")
    render_details(document, highlight_terms=assignment["supporting_terms"])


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
