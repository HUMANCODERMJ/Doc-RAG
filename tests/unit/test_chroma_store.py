"""Unit tests for ChromaStore (Milestone 3)."""

import os
import shutil
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import (
    IncompatibleConfigurationError,
    VectorStoreError,
)
from app.core.models import DocumentChunk
from app.storage.chroma_store import ChromaStore, create_chroma_store


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


@pytest.fixture
def temp_chroma_dir():
    """Create a temporary directory for ChromaDB."""
    tmp = tempfile.mkdtemp()
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def chroma_settings(temp_chroma_dir):
    reset_settings()
    return Settings(
        chroma_persist_directory=temp_chroma_dir,
        chroma_collection_name="test_collection",
        chroma_distance_metric="cosine",
        embedding_model_name="gemini-embedding-001",
        embedding_dimensions=768,
        embedding_task_type="RETRIEVAL_DOCUMENT",
        embedding_query_task_type="RETRIEVAL_QUERY",
    )


def make_chunk(text: str = "test text", doc_id=None, chunk_index=0) -> DocumentChunk:
    doc_id = doc_id or uuid4()
    # Ensure doc_id is a UUID object
    if isinstance(doc_id, str):
        doc_id = UUID(doc_id)
    return DocumentChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        text=text,
        approximate_token_count=10,
    )


def test_chroma_store_creation(chroma_settings):
    """ChromaStore should initialize and create collection."""
    store = ChromaStore(settings=chroma_settings)
    collection = store._get_collection()
    assert collection is not None
    assert collection.name == "test_collection"


def test_add_chunks_and_search(chroma_settings):
    """Should store chunks and retrieve them via search."""
    store = ChromaStore(settings=chroma_settings)
    doc_id = str(uuid4())
    chunks = [make_chunk(f"chunk {i}", doc_id=UUID(doc_id), chunk_index=i) for i in range(3)]
    embeddings = [[float(i)/10.0]*768 for i in range(3)]

    store.add_chunks(doc_id, chunks, embeddings)

    # Search
    query_emb = [0.1]*768
    results = store.search(query_emb, top_k=3, document_id=doc_id)

    assert len(results) == 3
    for chunk, distance in results:
        assert isinstance(chunk, DocumentChunk)
        assert str(chunk.document_id) == doc_id


def test_search_filters_by_document_id(chroma_settings):
    """Search should filter by document_id when provided."""
    store = ChromaStore(settings=chroma_settings)
    doc1 = str(uuid4())
    doc2 = str(uuid4())

    chunks1 = [make_chunk("doc1 text", doc_id=UUID(doc1), chunk_index=0)]
    chunks2 = [make_chunk("doc2 text", doc_id=UUID(doc2), chunk_index=0)]
    embeddings = [[0.1]*768, [0.9]*768]

    store.add_chunks(doc1, chunks1, [embeddings[0]])
    store.add_chunks(doc2, chunks2, [embeddings[1]])

    # Search only doc1
    results = store.search([0.1]*768, top_k=5, document_id=doc1)
    assert len(results) == 1
    assert str(results[0][0].document_id) == doc1

    # Search only doc2
    results = store.search([0.1]*768, top_k=5, document_id=doc2)
    assert len(results) == 1
    assert str(results[0][0].document_id) == doc2


def test_search_without_filter_returns_all(chroma_settings):
    """Search without document filter should return all."""
    store = ChromaStore(settings=chroma_settings)
    doc1 = str(uuid4())
    doc2 = str(uuid4())

    chunks1 = [make_chunk("doc1 text", doc_id=UUID(doc1), chunk_index=0)]
    chunks2 = [make_chunk("doc2 text", doc_id=UUID(doc2), chunk_index=0)]
    embeddings = [[0.1]*768, [0.9]*768]

    store.add_chunks(doc1, chunks1, [embeddings[0]])
    store.add_chunks(doc2, chunks2, [embeddings[1]])

    results = store.search([0.1]*768, top_k=5)
    assert len(results) == 2


def test_delete_document(chroma_settings):
    """delete_document should remove all chunks for a document."""
    store = ChromaStore(settings=chroma_settings)
    doc_id = str(uuid4())
    chunks = [make_chunk(f"chunk {i}", doc_id=UUID(doc_id), chunk_index=i) for i in range(3)]
    embeddings = [[float(i)/10.0]*768 for i in range(3)]

    store.add_chunks(doc_id, chunks, embeddings)

    # Verify exists
    assert store.document_chunk_count(doc_id) == 3

    # Delete
    store.delete_document(doc_id)

    # Verify deleted
    assert store.document_chunk_count(doc_id) == 0


def test_dimension_mismatch_on_add_raises(chroma_settings):
    """Adding chunks with wrong dimension should raise VectorStoreError."""
    store = ChromaStore(settings=chroma_settings)
    doc_id = str(uuid4())
    chunks = [make_chunk("test", doc_id=UUID(doc_id))]
    # Wrong dimension (512 instead of 768)
    embeddings = [[0.1]*512]

    with pytest.raises(VectorStoreError, match="dimension"):
        store.add_chunks(doc_id, chunks, embeddings)


def test_dimension_mismatch_on_search_raises(chroma_settings):
    """Searching with wrong dimension should raise VectorStoreError."""
    store = ChromaStore(settings=chroma_settings)
    # Wrong dimension (512 instead of 768)
    query_emb = [0.1]*512

    with pytest.raises(VectorStoreError, match="dimension"):
        store.search(query_emb, top_k=3)


def test_incompatible_configuration_raises(temp_chroma_dir):
    """Collection with incompatible config should raise IncompatibleConfigurationError."""
    # Create first store with one config
    settings1 = Settings(
        chroma_persist_directory=temp_chroma_dir,
        chroma_collection_name="test_collection",
        chroma_distance_metric="cosine",
        embedding_model_name="gemini-embedding-001",
        embedding_dimensions=768,
        embedding_task_type="RETRIEVAL_DOCUMENT",
        embedding_query_task_type="RETRIEVAL_QUERY",
    )
    store1 = ChromaStore(settings=settings1)
    doc_id = str(uuid4())
    store1.add_chunks(doc_id, [make_chunk("test", doc_id=UUID(doc_id))], [[0.1]*768])

    # Now create second store with different config (different embedding model)
    settings2 = Settings(
        chroma_persist_directory=temp_chroma_dir,
        chroma_collection_name="test_collection",
        chroma_distance_metric="cosine",
        embedding_model_name="different-model",
        embedding_dimensions=768,
        embedding_task_type="RETRIEVAL_DOCUMENT",
        embedding_query_task_type="RETRIEVAL_QUERY",
    )

    with pytest.raises(IncompatibleConfigurationError):
        ChromaStore(settings=settings2)


def test_duplicate_ids_upsert(chroma_settings):
    """Adding chunks with duplicate IDs should upsert, not fail."""
    store = ChromaStore(settings=chroma_settings)
    doc_id = str(uuid4())
    chunk = make_chunk("original", doc_id=UUID(doc_id), chunk_index=0)
    embeddings = [[0.1]*768]

    # Add first time
    store.add_chunks(doc_id, [chunk], embeddings)
    assert store.document_chunk_count(doc_id) == 1

    # Add with same chunk_id but different text - should upsert
    new_chunk = DocumentChunk(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        chunk_index=0,
        page_start=1,
        page_end=1,
        text="updated",
        approximate_token_count=10,
    )
    store.add_chunks(doc_id, [new_chunk], embeddings)
    assert store.document_chunk_count(doc_id) == 1


def test_persistence_across_restarts(chroma_settings):
    """Data should persist across store restarts."""
    doc_id = str(uuid4())
    chunks = [make_chunk("persistent text", doc_id=UUID(doc_id))]
    embeddings = [[0.1]*768]

    # First store instance
    store1 = ChromaStore(settings=chroma_settings)
    store1.add_chunks(doc_id, chunks, embeddings)

    # Second store instance (new object)
    store2 = ChromaStore(settings=chroma_settings)
    results = store2.search([0.1]*768, top_k=5, document_id=doc_id)

    assert len(results) == 1
    assert results[0][0].text == "persistent text"


def test_get_document_chunks(chroma_settings):
    """get_document_chunks should retrieve all chunks for a document."""
    store = ChromaStore(settings=chroma_settings)
    doc_id = str(uuid4())
    doc_uuid = UUID(doc_id)
    chunks = [make_chunk(f"chunk {i}", doc_id=doc_uuid, chunk_index=i) for i in range(3)]
    embeddings = [[float(i)/10.0]*768 for i in range(3)]

    store.add_chunks(doc_id, chunks, embeddings)

    retrieved = store.get_document_chunks(doc_id)
    assert len(retrieved) == 3
    assert {c.text for c in retrieved} == {"chunk 0", "chunk 1", "chunk 2"}


def test_empty_add_chunks_noop(chroma_settings):
    """add_chunks with empty list should be a no-op."""
    store = ChromaStore(settings=chroma_settings)
    store.add_chunks("doc-id", [], [])
    # Should not raise


def test_distance_metric_cosine(chroma_settings):
    """Collection should use cosine distance metric."""
    store = ChromaStore(settings=chroma_settings)
    collection = store._get_collection()
    # The metadata should contain hnsw:space = cosine
    metadata = collection.metadata
    assert metadata is not None
    assert metadata.get("hnsw:space") == "cosine"