"""Unit tests for modules.preprocessing."""

from __future__ import annotations

import math

from modules.preprocessing import (
    extract_processed_texts,
    preprocess_documents,
    preprocess_text,
)


class TestPreprocessText:
    def test_normalizes_case_punctuation_and_whitespace(self) -> None:
        raw = "  Breaking: AI-Powered Search, Cloud & Data!! \n\t Ready?  "
        assert preprocess_text(raw) == "breaking ai powered search cloud data ready"

    def test_handles_empty_and_missing_values(self) -> None:
        assert preprocess_text("") == ""
        assert preprocess_text("   \n\t  ") == ""
        assert preprocess_text(None) == ""
        assert preprocess_text(float("nan")) == ""
        assert preprocess_text(math.nan) == ""
        assert preprocess_text("NaN") == ""
        assert preprocess_text("None") == ""
        assert preprocess_text("<NA>") == ""

    def test_strips_urls_and_emails(self) -> None:
        raw = "Read more at https://example.com/news?id=42 or contact editor@news.org today."
        assert preprocess_text(raw) == "read more at or contact today"

    def test_handles_possessives_and_contractions(self) -> None:
        raw = "The team's coach doesn't expect delays in Q4's launch."
        assert preprocess_text(raw) == "the team coach doesnt expect delays in q4 launch"

    def test_preserves_meaningful_unicode_and_numbers(self) -> None:
        raw = "Café revenue grew 5G in 2026!"
        assert preprocess_text(raw) == "café revenue grew 5g in 2026"

    def test_optional_remove_digits_only(self) -> None:
        raw = "Revenue rose 25 percent in 2026 with 5G rollout."
        assert preprocess_text(raw, remove_digits_only=True) == "revenue rose percent in with 5g rollout"

    def test_punctuation_only_returns_empty(self) -> None:
        assert preprocess_text("!!! --- ... ???") == ""


class TestPreprocessDocuments:
    def test_preserves_ids_order_and_never_uses_category(self) -> None:
        records = [
            {
                "id": "DOC-0001",
                "title": "Market Rally",
                "content": "Stocks surged after earnings!",
                "source": "news.csv",
                "category": "SECRET_FINANCE_LABEL",
            },
            {
                "id": "DOC-0002",
                "title": "Empty Body",
                "content": None,
                "source": "news.csv",
                "category": "SECRET_SPORTS_LABEL",
            },
        ]

        processed = preprocess_documents(records)

        assert [r["id"] for r in processed] == ["DOC-0001", "DOC-0002"]
        assert processed[0]["processed_text"] == "stocks surged after earnings"
        assert "secret" not in processed[0]["processed_text"]
        assert processed[1]["processed_text"] == ""
        # Original records must not be mutated.
        assert "processed_text" not in records[0]

    def test_include_title_avoids_duplication_when_content_starts_with_title(self) -> None:
        records = [
            {
                "id": "DOC-0001",
                "title": "Space launch succeeds",
                "content": "Space launch succeeds from coastal pad.",
            },
            {
                "id": "DOC-0002",
                "title": "Space launch",
                "content": "Rockets reached orbit ahead of schedule.",
            },
        ]
        texts = extract_processed_texts(records, include_title=True)
        assert texts[0] == "space launch succeeds from coastal pad"
        assert texts[1] == "space launch rockets reached orbit ahead of schedule"
