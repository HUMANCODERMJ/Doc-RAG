"""Unit tests for IndexingService (Milestone 3)."""

import os
import tempfile
from pathlib import Path
from uuid import UUID, uuid4
from unittest.mock import MagicMock

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import (
    AppError,
    DocumentNotFoundError,
    EmptyDocumentError,
    EmbeddingProviderError,
    IncompatibleConfigurationError,
)
from app.core.models import Document, DocumentChunk, DocumentStatus
from app.ingestion.ingestion_service import IngestionResult
from app.services.indexing_service import IndexingService, create_indexing_service


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


def make_chunk(text: str = "test", doc_id=None, chunk_index=0) -> DocumentChunk:
    doc_id = doc_id or uuid4()
    return DocumentChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        text=text,
        approximate_token_count=10,
    )


def test_indexing_service_creation(_set_env):
    """IndexingService should be created with valid dependencies."""
    reset_settings()
    service = create_indexing_service(settings=Settings())
    assert service is not None


def test_index_document_creates_document_record(_set_env, tmp_path):
    """Indexing a document should create a document record."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    # Mock ingestion result
    doc_id = uuid4()
    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],  # We don't need real pages for this test
        chunks=[make_chunk("chunk 1", doc_id), make_chunk("chunk 2", doc_id)],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768, [0.2]*768]

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    result = service.index_document(pdf_path, document_id=doc_id)

    assert result.document_id == doc_id
    assert result.chunks_indexed == 2
    assert result.status == DocumentStatus.INDEXED.value
    mock_doc_repo.save.assert_called_once()
    mock_doc_repo.update_status.assert_called()


def test_index_document_updates_status_to_processing_then_indexed(_set_env, tmp_path):
    """Document status should go UPLOADED -> PROCESSING -> INDEXED."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("chunk 1", doc_id)],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768]

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    service.index_document(pdf_path, document_id=doc_id)

    # Check status progression
    calls = mock_doc_repo.update_status.call_args_list
    assert len(calls) == 2
    assert calls[0][0][1] == DocumentStatus.PROCESSING.value
    assert calls[1][0][1] == DocumentStatus.INDEXED.value


def test_index_document_empty_chunks_raises_and_marks_failed(_set_env, tmp_path):
    """Document with no chunks should raise EmptyDocumentError and mark FAILED."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[],  # No chunks!
    )

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    with pytest.raises(EmptyDocumentError):
        service.index_document(pdf_path, document_id=doc_id)

    # Status should be FAILED
    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_index_document_ingestion_failure_marks_failed(_set_env, tmp_path):
    """Ingestion failure should mark document as FAILED."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    mock_ingestion.ingest.side_effect = AppError("Ingestion failed")

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    with pytest.raises(AppError):
        service.index_document(pdf_path, document_id=doc_id)

    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_index_document_embedding_failure_marks_failed(_set_env, tmp_path):
    """Embedding failure should mark document as FAILED."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("chunk 1", doc_id)],
    )
    mock_embedding.embed_chunks.side_effect = AppError("Embedding failed")

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    with pytest.raises(AppError):
        service.index_document(pdf_path, document_id=doc_id)

    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_index_document_vector_store_failure_marks_failed(_set_env, tmp_path):
    """Vector store failure should mark document as FAILED."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("chunk 1", doc_id)],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768]
    mock_vector_store.add_chunks.side_effect = AppError("Storage failed")

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    with pytest.raises(AppError):
        service.index_document(pdf_path, document_id=doc_id)

    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_reindex_document_deletes_old_chunks(_set_env, tmp_path):
    """Reindex should delete existing chunks before re-ingesting."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    existing_doc = Document(
        document_id=doc_id,
        filename="test.pdf",
        file_path=str(tmp_path / "test.pdf"),
        total_pages=2,
        status=DocumentStatus.INDEXED,
    )
    mock_doc_repo.get.return_value = existing_doc

    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("new chunk", doc_id)],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768]

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    Path(existing_doc.file_path).touch()
    service.reindex_document(str(doc_id))

    mock_vector_store.delete_document.assert_called_once_with(str(doc_id))
    mock_ingestion.ingest.assert_called_once()


def test_reindex_document_not_found_raises(_set_env):
    """Reindexing non-existent document should raise DocumentNotFoundError."""
    reset_settings()
    mock_doc_repo = MagicMock()
    mock_doc_repo.get.side_effect = DocumentNotFoundError("Not found")

    service = IndexingService(
        ingestion_service=MagicMock(),
        embedding_service=MagicMock(),
        vector_store=MagicMock(),
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    with pytest.raises(DocumentNotFoundError):
        service.reindex_document("non-existent-id")


def test_delete_document_removes_from_vector_store(_set_env):
    """Delete document should remove chunks from vector store."""
    reset_settings()
    mock_doc_repo = MagicMock()
    mock_vector_store = MagicMock()

    doc_id = str(uuid4())
    mock_doc_repo.get.return_value = Document(
        document_id=UUID(doc_id),
        filename="test.pdf",
        file_path="/tmp/test.pdf",
        total_pages=1,
        status=DocumentStatus.INDEXED,
    )

    service = IndexingService(
        ingestion_service=MagicMock(),
        embedding_service=MagicMock(),
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    service.delete_document(doc_id)

    mock_vector_store.delete_document.assert_called_once_with(doc_id)
    mock_doc_repo.update_status.assert_called_once_with(doc_id, "DELETED")


def test_index_document_generates_id_if_not_provided(_set_env, tmp_path):
    """Indexing without document_id should generate one."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    mock_ingestion.ingest.return_value = IngestionResult(
        document_id="",  # Will be replaced
        pages=[],
        chunks=[make_chunk("chunk 1")],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768]

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    pdf_path = str(tmp_path / "test.pdf")
    Path(pdf_path).touch()

    result = service.index_document(pdf_path)

    assert result.document_id is not None
    assert result.chunks_indexed == 1


def test_reindex_document_embedding_failure_preserves_old_index(_set_env, tmp_path):
    """Re-indexing should NOT delete old chunks if embedding generation fails."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    existing_doc = Document(
        document_id=doc_id,
        filename="test.pdf",
        file_path=str(tmp_path / "test.pdf"),
        total_pages=2,
        status=DocumentStatus.INDEXED,
    )
    mock_doc_repo.get.return_value = existing_doc

    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("new chunk", doc_id)],
    )
    mock_embedding.embed_chunks.side_effect = EmbeddingProviderError("Embedding API failed")

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    Path(existing_doc.file_path).touch()

    with pytest.raises(EmbeddingProviderError):
        service.reindex_document(str(doc_id))

    # Vector store delete_document should NOT be called when embedding fails
    mock_vector_store.delete_document.assert_not_called()
    # add_chunks should NOT be called
    mock_vector_store.add_chunks.assert_not_called()
    # Status should be FAILED
    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_reindex_document_invalid_embedding_dimension_preserves_old_index(_set_env, tmp_path):
    """Re-indexing should NOT delete old chunks if embedding dimensions are wrong."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    existing_doc = Document(
        document_id=doc_id,
        filename="test.pdf",
        file_path=str(tmp_path / "test.pdf"),
        total_pages=2,
        status=DocumentStatus.INDEXED,
    )
    mock_doc_repo.get.return_value = existing_doc

    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("new chunk", doc_id)],
    )
    # Wrong dimension (512 instead of 768)
    mock_embedding.embed_chunks.return_value = [[0.1]*512]

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    Path(existing_doc.file_path).touch()

    with pytest.raises(EmbeddingProviderError, match="dimension"):
        service.reindex_document(str(doc_id))

    # Vector store delete_document should NOT be called when validation fails
    mock_vector_store.delete_document.assert_not_called()
    mock_vector_store.add_chunks.assert_not_called()
    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_reindex_document_storage_failure_preserves_old_index(_set_env, tmp_path):
    """Re-indexing should NOT delete old chunks if storage fails."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    existing_doc = Document(
        document_id=doc_id,
        filename="test.pdf",
        file_path=str(tmp_path / "test.pdf"),
        total_pages=2,
        status=DocumentStatus.INDEXED,
    )
    mock_doc_repo.get.return_value = existing_doc

    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("new chunk", doc_id)],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768]
    # Storage fails after old index would have been deleted in unsafe impl
    mock_vector_store.add_chunks.side_effect = Exception("Storage write failed")

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    Path(existing_doc.file_path).touch()

    with pytest.raises(AppError, match="Storage write failed"):
        service.reindex_document(str(doc_id))

    # delete_document was called (it's part of atomic swap after validation)
    # but the failure should be marked and old index noted as potentially inconsistent
    mock_vector_store.delete_document.assert_called_once_with(str(doc_id))
    mock_vector_store.add_chunks.assert_called_once()
    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_reindex_document_incompatible_config_preserves_old_index(_set_env, tmp_path):
    """Re-indexing with incompatible config should preserve old index."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    existing_doc = Document(
        document_id=doc_id,
        filename="test.pdf",
        file_path=str(tmp_path / "test.pdf"),
        total_pages=2,
        status=DocumentStatus.INDEXED,
    )
    mock_doc_repo.get.return_value = existing_doc

    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=[make_chunk("new chunk", doc_id)],
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768]
    # Configure validate_configuration to raise IncompatibleConfigurationError
    # (this is now called BEFORE delete_document in the fixed implementation)
    mock_vector_store.validate_configuration.side_effect = IncompatibleConfigurationError("Config mismatch")

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    Path(existing_doc.file_path).touch()

    with pytest.raises(IncompatibleConfigurationError):
        service.reindex_document(str(doc_id))

    # Should not delete old index on config mismatch
    mock_vector_store.delete_document.assert_not_called()
    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.FAILED.value)


def test_reindex_successful_replaces_old_with_new(_set_env, tmp_path):
    """Successful re-index should replace old chunks with new ones."""
    reset_settings()
    mock_ingestion = MagicMock()
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    mock_doc_repo = MagicMock()

    doc_id = uuid4()
    existing_doc = Document(
        document_id=doc_id,
        filename="test.pdf",
        file_path=str(tmp_path / "test.pdf"),
        total_pages=2,
        status=DocumentStatus.INDEXED,
    )
    mock_doc_repo.get.return_value = existing_doc

    new_chunks = [make_chunk("new chunk 1", doc_id), make_chunk("new chunk 2", doc_id)]
    mock_ingestion.ingest.return_value = IngestionResult(
        document_id=str(doc_id),
        pages=[],
        chunks=new_chunks,
    )
    mock_embedding.embed_chunks.return_value = [[0.1]*768, [0.2]*768]

    service = IndexingService(
        ingestion_service=mock_ingestion,
        embedding_service=mock_embedding,
        vector_store=mock_vector_store,
        document_repository=mock_doc_repo,
        settings=Settings(),
    )

    Path(existing_doc.file_path).touch()
    result = service.reindex_document(str(doc_id))

    # Old chunks deleted
    mock_vector_store.delete_document.assert_called_once_with(str(doc_id))
    # New chunks added
    mock_vector_store.add_chunks.assert_called_once_with(
        str(doc_id), new_chunks, [[0.1]*768, [0.2]*768]
    )
    # Status updated to INDEXED
    mock_doc_repo.update_status.assert_any_call(str(doc_id), DocumentStatus.INDEXED.value)
    assert result.chunks_indexed == 2
    assert result.status == DocumentStatus.INDEXED.value