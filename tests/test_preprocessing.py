from modules.preprocessing import preprocess_documents, preprocess_text


def test_preprocess_empty_and_whitespace_text() -> None:
    assert preprocess_text("") == ""
    assert preprocess_text(" \t\n ") == ""


def test_preprocess_normalizes_case_punctuation_and_whitespace() -> None:
    assert preprocess_text("  HELLO,   World! AI's ready. ") == "hello world ai s ready"


def test_stop_words_are_explicit_and_unicode_is_preserved() -> None:
    assert preprocess_text("The policy changed", stop_words={"the"}) == "policy changed"
    assert preprocess_text("សួស្តី, โลก") == "សួស្តី โลก"


def test_document_records_are_copied_in_order_and_keep_ids() -> None:
    documents = [
        {"id": "DOC-1", "content": "ONE!", "category": "private"},
        {"id": "DOC-2", "content": "  "},
    ]

    cleaned = preprocess_documents(documents)

    assert [row["id"] for row in cleaned] == ["DOC-1", "DOC-2"]
    assert [row["processed_content"] for row in cleaned] == ["one", ""]
    assert documents[0] == {"id": "DOC-1", "content": "ONE!", "category": "private"}
