"""Document table and detail rendering helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import pandas as pd
import streamlit as st

from modules.document_manager import content_preview
from ui.components import esc

_EMPTY = "—"


def build_table_frame(documents: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Convert normalized documents into the display table."""
    return pd.DataFrame(
        [
            {
                "Title": document["title"],
                "Source": document["source"],
                "Category": document.get("category") or _EMPTY,
                "Preview": content_preview(document["content"]),
            }
            for document in documents
        ]
    )


def render_table(
    documents: Sequence[dict[str, Any]],
    *,
    key: str,
    selectable: bool = True,
) -> str | None:
    """Render a dataframe and return the selected document id when allowed."""
    if not documents:
        return None

    event = st.dataframe(
        build_table_frame(documents),
        key=key,
        hide_index=True,
        width="stretch",
        height=min(480, 44 + 35 * len(documents)),
        on_select="rerun" if selectable else "ignore",
        selection_mode="single-cell",
        column_config={
            "Title": st.column_config.TextColumn("Title", width="medium"),
            "Source": st.column_config.TextColumn("Source", width="small"),
            "Category": st.column_config.TextColumn("Category", width="small"),
            "Preview": st.column_config.TextColumn("Preview", width="large"),
        },
    )

    selected_cells = getattr(getattr(event, "selection", None), "cells", []) or []
    if selected_cells:
        index = selected_cells[0][0]
        if 0 <= index < len(documents):
            return str(documents[index]["id"])
    return None


def _highlight_text(content: str, terms: Sequence[str]) -> str:
    """Escape document text and highlight whole-word cluster terms."""
    usable_terms = sorted({term for term in terms if term}, key=len, reverse=True)
    if not usable_terms:
        return esc(content)

    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(term) for term in usable_terms) + r")(?!\w)",
        re.IGNORECASE,
    )
    pieces: list[str] = []
    cursor = 0
    for match in pattern.finditer(content):
        pieces.append(esc(content[cursor : match.start()]))
        pieces.append(f'<mark class="cluster-highlight">{esc(match.group(0))}</mark>')
        cursor = match.end()
    pieces.append(esc(content[cursor:]))
    return "".join(pieces)


def render_details(
    document: dict[str, Any], *, highlight_terms: Sequence[str] | None = None
) -> None:
    """Render metadata and the full document text."""
    meta = [
        ("ID", str(document["id"])),
        ("Source", str(document["source"])),
        ("Category", str(document.get("category") or "Not provided")),
    ]
    pills = "".join(
        f'<span class="tag">{esc(label)} <strong>{esc(value)}</strong></span>'
        for label, value in meta
    )
    content_html = (
        _highlight_text(document["content"], highlight_terms or ())
        if highlight_terms
        else esc(document["content"])
    )
    st.html(
        f'<div class="doc-meta">{pills}</div>'
        f'<div class="doc-content">{content_html}</div>'
    )
