"""Unit tests for DocumentStore (Milestone 3)."""

import json
import tempfile
import shutil
from pathlib import Path
from uuid import uuid4

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import DocumentNotFoundError, VectorStoreError
from app.core.models import Document, DocumentStatus
from app.storage.document_store import DocumentStore, create_document_store


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


@pytest.fixture
def temp_storage_dir():
    tmp = tempfile.mkdtemp()
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


def test_document_store_creation(temp_storage_dir):
    """DocumentStore should initialize with storage directory."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)
    assert store._storage_dir.exists()


def test_save_and_get_document(temp_storage_dir):
    """Should save and retrieve a document."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    doc = Document(
        document_id=uuid4(),
        filename="test.pdf",
        file_path="/tmp/test.pdf",
        total_pages=5,
        status=DocumentStatus.UPLOADED,
    )

    store.save(doc)
    retrieved = store.get(str(doc.document_id))

    assert retrieved.document_id == doc.document_id
    assert retrieved.filename == "test.pdf"
    assert retrieved.total_pages == 5
    assert retrieved.status == DocumentStatus.UPLOADED


def test_get_nonexistent_raises(temp_storage_dir):
    """Getting non-existent document should raise DocumentNotFoundError."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    with pytest.raises(DocumentNotFoundError):
        store.get(str(uuid4()))


def test_list_all_documents(temp_storage_dir):
    """Should list all saved documents."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    doc1 = Document(document_id=uuid4(), filename="a.pdf", file_path="/a.pdf", total_pages=1)
    doc2 = Document(document_id=uuid4(), filename="b.pdf", file_path="/b.pdf", total_pages=2)

    store.save(doc1)
    store.save(doc2)

    all_docs = store.list_all()
    assert len(all_docs) == 2
    filenames = {d.filename for d in all_docs}
    assert filenames == {"a.pdf", "b.pdf"}


def test_update_status(temp_storage_dir):
    """Should update document status."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    doc = Document(document_id=uuid4(), filename="test.pdf", file_path="/tmp/test.pdf")
    store.save(doc)

    store.update_status(str(doc.document_id), DocumentStatus.INDEXED.value)

    retrieved = store.get(str(doc.document_id))
    assert retrieved.status == DocumentStatus.INDEXED


def test_update_status_invalid_raises(temp_storage_dir):
    """Invalid status should raise ValueError."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    doc = Document(document_id=uuid4(), filename="test.pdf", file_path="/tmp/test.pdf")
    store.save(doc)

    with pytest.raises(ValueError, match="Invalid document status"):
        store.update_status(str(doc.document_id), "INVALID_STATUS")


def test_update_status_nonexistent_raises(temp_storage_dir):
    """Updating non-existent document should raise DocumentNotFoundError."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    with pytest.raises(DocumentNotFoundError):
        store.update_status(str(uuid4()), DocumentStatus.INDEXED.value)


def test_persistence_across_restarts(temp_storage_dir):
    """Documents should persist across store restarts."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)

    doc = Document(
        document_id=uuid4(),
        filename="persistent.pdf",
        file_path="/tmp/persistent.pdf",
        total_pages=10,
        status=DocumentStatus.INDEXED,
    )

    # First store instance
    store1 = DocumentStore(settings=settings)
    store1.save(doc)

    # Second store instance
    store2 = DocumentStore(settings=settings)
    retrieved = store2.get(str(doc.document_id))

    assert retrieved.document_id == doc.document_id
    assert retrieved.filename == "persistent.pdf"
    assert retrieved.status == DocumentStatus.INDEXED


def test_index_file_created(temp_storage_dir):
    """documents_index.json should be created on first save."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    # File doesn't exist until first save
    assert not store._index_file.exists()

    # Add a document - this creates the file
    doc = Document(document_id=uuid4(), filename="test.pdf", file_path="/tmp/test.pdf")
    store.save(doc)

    assert store._index_file.exists()
    with open(store._index_file) as f:
        data = json.load(f)
        assert str(doc.document_id) in data
        assert data[str(doc.document_id)]["filename"] == "test.pdf"


def test_filename_validation(temp_storage_dir):
    """Filename should be stripped and validated."""
    settings = Settings(pdf_upload_directory=temp_storage_dir)
    store = DocumentStore(settings=settings)

    doc = Document(
        document_id=uuid4(),
        filename="  test.pdf  ",
        file_path="/tmp/test.pdf",
    )

    store.save(doc)
    retrieved = store.get(str(doc.document_id))
    assert retrieved.filename == "test.pdf"  # Stripped


def test_empty_filename_raises():
    """Empty filename should raise ValueError."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Document(document_id=uuid4(), filename="", file_path="/tmp/test.pdf")