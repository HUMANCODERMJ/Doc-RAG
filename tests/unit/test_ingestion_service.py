"""Integration tests for the ingestion pipeline (Milestone 2)."""

import os
import tempfile
from uuid import uuid4

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import EmptyDocumentError, InvalidPDFError
from app.core.models import DocumentChunk, ExtractedPage
from app.ingestion.ingestion_service import (
    IngestionResult,
    IngestionService,
    create_ingestion_service,
)


@pytest.fixture
def _set_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a minimal valid environment for Settings."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


@pytest.fixture
def pipeline(pdf_path: str, _set_env: None):
    """Build a real ingestion service pointing at `pdf_path`."""
    reset_settings()
    settings = Settings(chunk_size=800, chunk_overlap=120, min_chunk_size=100)
    service = create_ingestion_service(settings=settings)
    return service, pdf_path


def test_pipeline_extract_clean_chunk(
    pipeline, _set_env: None
) -> None:
    """Full pipeline: extract -> clean -> chunk should preserve page provenance."""
    service, pdf_path = pipeline
    result = service.ingest(str(uuid4()), pdf_path)

    assert isinstance(result, IngestionResult)
    assert result.chunk_count > 0
    assert result.page_count > 0
    assert result.document_id is not None

    for page in result.pages:
        assert isinstance(page, ExtractedPage)
        assert page.page_number >= 1

    for chunk in result.chunks:
        assert isinstance(chunk, DocumentChunk)
        assert chunk.chunk_index >= 0
        assert chunk.page_start >= 1
        assert chunk.page_end >= chunk.page_start


def test_pipeline_page_provenance_survives(
    pipeline, _set_env: None
) -> None:
    """Page mapping must survive extraction, cleaning, and chunking."""
    service, pdf_path = pipeline
    result = service.ingest(str(uuid4()), pdf_path)

    max_page = max(page.page_number for page in result.pages)
    for chunk in result.chunks:
        assert 1 <= chunk.page_start <= max_page
        assert 1 <= chunk.page_end <= max_page
        assert chunk.page_start <= chunk.page_end


def test_pipeline_no_external_services(
    pipeline, _set_env: None
) -> None:
    """Pipeline should not require API keys, ChromaDB, or network."""
    service, pdf_path = pipeline
    result = service.ingest(str(uuid4()), pdf_path)
    assert result.chunk_count > 0
    assert result.has_extractable_text is True


def test_pipeline_missing_file_raises(
    pipeline, _set_env: None
) -> None:
    """Ingesting a missing file should propagate an error."""
    service, _ = pipeline
    with pytest.raises(Exception):
        service.ingest(str(uuid4()), "nonexistent.pdf")


def test_pipeline_invalid_pdf(temp_pdf_bytes, _set_env: None) -> None:
    """A corrupt PDF should raise InvalidPDFError."""
    reset_settings()
    service = create_ingestion_service(settings=Settings(chunk_size=800, chunk_overlap=120, min_chunk_size=100))

    corrupt_path = temp_pdf_bytes(b"this is not a pdf")
    with pytest.raises(InvalidPDFError):
        service.ingest(str(uuid4()), corrupt_path)


def test_pipeline_empty_document(temp_empty_pdf, _set_env: None) -> None:
    """A PDF with no extractable text should raise EmptyDocumentError."""
    reset_settings()
    service = create_ingestion_service(settings=Settings(chunk_size=800, chunk_overlap=120, min_chunk_size=100))

    with pytest.raises(EmptyDocumentError):
        service.ingest(str(uuid4()), temp_empty_pdf)


def test_pipeline_injection_of_test_dependencies(temp_pdf_bytes, _set_env: None) -> None:
    """The service should accept injected (mock/test) dependencies."""
    reset_settings()
    from unittest.mock import MagicMock

    doc_id = str(uuid4())
    mock_extractor = MagicMock()
    mock_extractor.extract.return_value = [
        ExtractedPage(document_id=uuid4(), page_number=1, text="Hello world"),
    ]
    mock_cleaner = MagicMock()
    mock_cleaner.clean.side_effect = lambda text: text.strip()
    mock_chunker = MagicMock()
    mock_chunker.chunk.return_value = [
        DocumentChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            chunk_index=0,
            page_start=1,
            page_end=1,
            text="Hello world",
            approximate_token_count=2,
        )
    ]

    service = IngestionService(
        pdf_extractor=mock_extractor,
        text_cleaner=mock_cleaner,
        text_chunker=mock_chunker,
        settings=Settings(chunk_size=800, chunk_overlap=120, min_chunk_size=100),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = os.path.join(tmpdir, "test.pdf")
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4 fake")
        result = service.ingest(doc_id, pdf_path)

    assert result.chunk_count == 1
    assert result.chunks[0].text == "Hello world"
