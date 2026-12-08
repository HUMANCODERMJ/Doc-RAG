"""Unit tests for core domain models."""

import pytest
from pydantic import ValidationError
from uuid import uuid4

from app.core.models import (
    Document,
    DocumentChunk,
    DocumentStatus,
    ExtractedPage,
    QuestionAnswer,
    RetrievedChunk,
    SourceReference,
)


def test_document_defaults() -> None:
    """Document should default status to UPLOADED and generate IDs."""
    doc = Document(filename="test.pdf", file_path="/tmp/test.pdf")
    assert doc.document_id is not None
    assert doc.filename == "test.pdf"
    assert doc.file_path == "/tmp/test.pdf"
    assert doc.total_pages == 0
    assert doc.status == DocumentStatus.UPLOADED
    assert doc.created_at is not None


def test_document_all_statuses() -> None:
    """DocumentStatus should support UPLOADED, PROCESSING, INDEXED, FAILED."""
    assert {s.value for s in DocumentStatus} == {
        "UPLOADED",
        "PROCESSING",
        "INDEXED",
        "FAILED",
    }


def test_document_filename_whitespace_rejected() -> None:
    """Document should reject whitespace-only filenames."""
    with pytest.raises(ValidationError):
        Document(filename="   ", file_path="/tmp/x.pdf")


def test_extracted_page_page_number_one_based() -> None:
    """ExtractedPage page_number must be one-based (>= 1)."""
    page = ExtractedPage(document_id=uuid4(), page_number=1, text="hello world")
    assert page.page_number == 1

    with pytest.raises(ValidationError):
        ExtractedPage(document_id=uuid4(), page_number=0, text="hello")


def test_extracted_page_empty_text_allowed() -> None:
    """ExtractedPage should allow empty text to preserve empty pages."""
    page = ExtractedPage(document_id=uuid4(), page_number=1, text="")
    assert page.text == ""

    page = ExtractedPage(document_id=uuid4(), page_number=2, text="   ")
    assert page.text == ""


def test_document_chunk_page_end_gte_page_start() -> None:
    """DocumentChunk page_end must be >= page_start."""
    chunk = DocumentChunk(
        document_id=uuid4(),
        chunk_index=0,
        page_start=3,
        page_end=5,
        text="sample text",
    )
    assert chunk.page_end == 5

    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id=uuid4(),
            chunk_index=0,
            page_start=5,
            page_end=3,
            text="sample text",
        )


def test_document_chunk_empty_text_rejected() -> None:
    """DocumentChunk should reject empty text."""
    with pytest.raises(ValidationError):
        DocumentChunk(
            document_id=uuid4(),
            chunk_index=0,
            page_start=1,
            page_end=1,
            text="   ",
        )


def test_retrieved_chunk_source_normalized() -> None:
    """RetrievedChunk source should be lowercased and non-empty."""
    chunk = DocumentChunk(
        document_id=uuid4(),
        chunk_index=0,
        page_start=1,
        page_end=1,
        text="sample",
    )
    rc = RetrievedChunk(chunk=chunk, source="Dense", rank=1, score=0.95)
    assert rc.source == "dense"

    with pytest.raises(ValidationError):
        RetrievedChunk(chunk=chunk, source="   ", rank=1, score=0.95)


def test_source_reference_page_end_gte_page_start() -> None:
    """SourceReference page_end must be >= page_start."""
    ref = SourceReference(
        document_id=uuid4(),
        chunk_id=uuid4(),
        page_start=2,
        page_end=4,
    )
    assert ref.page_end == 4

    with pytest.raises(ValidationError):
        SourceReference(
            document_id=uuid4(),
            chunk_id=uuid4(),
            page_start=4,
            page_end=2,
        )


def test_question_answer_defaults() -> None:
    """QuestionAnswer should default sources to empty list and metadata to None."""
    qa = QuestionAnswer(question="What is X?", answer="X is Y.")
    assert qa.sources == []
    assert qa.retrieval_metadata is None
    assert qa.document_id is None


def test_question_answer_empty_fields_rejected() -> None:
    """QuestionAnswer should reject empty question or answer."""
    with pytest.raises(ValidationError):
        QuestionAnswer(question="   ", answer="X is Y.")

    with pytest.raises(ValidationError):
        QuestionAnswer(question="What is X?", answer="   ")
