"""Streamlit session-state keys and small persistence helpers."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

DOCUMENTS_KEY = "documents"
IMPORTED_UPLOADS_KEY = "imported_uploads"
SELECTED_DOCUMENT_KEY = "selected_document_id"
PAGE_KEY = "doc_page"
PAGE_SIZE_KEY = "doc_page_size"
FLASH_KEY = "flash_message"
CLUSTERING_RESULT_KEY = "clustering_result"
EXPERIMENT_HISTORY_KEY = "experiment_history"


def init_session_state() -> None:
    """Create the session keys used across pages exactly once."""
    st.session_state.setdefault(DOCUMENTS_KEY, [])
    st.session_state.setdefault(IMPORTED_UPLOADS_KEY, set())
    st.session_state.setdefault(SELECTED_DOCUMENT_KEY, None)
    st.session_state.setdefault(PAGE_KEY, 0)
    st.session_state.setdefault(PAGE_SIZE_KEY, 10)
    st.session_state.setdefault(FLASH_KEY, None)
    st.session_state.setdefault(CLUSTERING_RESULT_KEY, None)
    st.session_state.setdefault(EXPERIMENT_HISTORY_KEY, [])


def documents() -> list[dict[str, object]]:
    """Return the shared document collection."""
    return st.session_state[DOCUMENTS_KEY]


def set_documents(value: list[dict[str, object]]) -> None:
    """Replace the shared document collection and clear stale clustering results."""
    st.session_state[DOCUMENTS_KEY] = value
    st.session_state[CLUSTERING_RESULT_KEY] = None


def reset_documents() -> None:
    """Clear documents and all state derived from them."""
    st.session_state[DOCUMENTS_KEY] = []
    st.session_state[IMPORTED_UPLOADS_KEY] = set()
    st.session_state[SELECTED_DOCUMENT_KEY] = None
    st.session_state[PAGE_KEY] = 0
    st.session_state[FLASH_KEY] = None
    st.session_state[CLUSTERING_RESULT_KEY] = None
    st.session_state[EXPERIMENT_HISTORY_KEY] = []


def clustering_result() -> Any | None:
    """Return the latest real clustering run result, or ``None`` if not yet run."""
    return st.session_state.get(CLUSTERING_RESULT_KEY)


def set_clustering_result(result: Any) -> None:
    """Store the latest real clustering run result in session state."""
    st.session_state[CLUSTERING_RESULT_KEY] = result


def clear_clustering_result() -> None:
    """Clear the stored clustering run result."""
    st.session_state[CLUSTERING_RESULT_KEY] = None


def experiment_history() -> list[dict[str, Any]]:
    """Return recorded real clustering runs for this session (newest first)."""
    return list(st.session_state.get(EXPERIMENT_HISTORY_KEY, []))


def record_experiment(result: Any) -> None:
    """Record a completed real clustering run in session experiment history."""
    history: list[dict[str, Any]] = st.session_state.setdefault(EXPERIMENT_HISTORY_KEY, [])
    run_number = len(history) + 1
    history.insert(
        0,
        {
            "run": f"Run {run_number}",
            "k": int(result.k),
            "initialization": str(result.initialization),
            "iterations": int(result.n_iterations),
            "sse": float(result.final_sse),
            "converged": bool(result.converged),
        },
    )


def upload_fingerprint(filename: str, payload: bytes) -> str:
    """Build a stable fingerprint so reruns cannot ingest a file twice."""
    digest = hashlib.sha256(payload).hexdigest()
    return f"{filename}:{digest}"


def set_flash(kind: str, message: str) -> None:
    """Queue a message to display after the next rerun."""
    st.session_state[FLASH_KEY] = (kind, message)


def pop_flash() -> tuple[str, str] | None:
    """Return and clear the queued message, if any."""
    message = st.session_state.get(FLASH_KEY)
    st.session_state[FLASH_KEY] = None
    return message


def reset_page() -> None:
    """Return pagination to the first page (used by filter callbacks)."""
    st.session_state[PAGE_KEY] = 0
