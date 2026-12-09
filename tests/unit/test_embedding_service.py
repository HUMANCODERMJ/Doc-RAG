"""Unit tests for EmbeddingService (Milestone 3)."""

from unittest.mock import MagicMock

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import EmbeddingProviderError
from app.core.models import DocumentChunk
from app.embeddings.embedding_service import create_embedding_service


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


def make_chunk(text: str = "test text", chunk_id=None, document_id=None) -> DocumentChunk:
    from uuid import uuid4
    return DocumentChunk(
        chunk_id=chunk_id or uuid4(),
        document_id=document_id or uuid4(),
        chunk_index=0,
        page_start=1,
        page_end=1,
        text=text,
        approximate_token_count=10,
    )


def test_embedding_service_creation(_set_env):
    """Embedding service should be created with valid settings."""
    reset_settings()
    service = create_embedding_service(settings=Settings(embedding_batch_size=2))
    assert service is not None


def test_embed_chunks_preserves_order(_set_env):
    """embed_chunks should return embeddings in the same order as input chunks."""
    reset_settings()
    # Use batch_size larger than chunk count to avoid multiple calls
    mock_provider = MagicMock()
    mock_provider.embed_batch.return_value = [[0.1]*768, [0.2]*768, [0.3]*768]

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_batch_size=10, embedding_dimensions=768),
    )

    chunks = [make_chunk(f"chunk {i}") for i in range(3)]
    embeddings = service.embed_chunks(chunks)

    assert len(embeddings) == 3
    assert embeddings[0] == [0.1]*768
    assert embeddings[1] == [0.2]*768
    assert embeddings[2] == [0.3]*768


def test_embed_chunks_batching(_set_env):
    """embed_chunks should process in batches."""
    reset_settings()
    mock_provider = MagicMock()
    mock_provider.embed_batch.side_effect = [
        [[0.1]*768, [0.2]*768],  # batch 1
        [[0.3]*768],             # batch 2
    ]

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_batch_size=2, embedding_dimensions=768),
    )

    chunks = [make_chunk(f"chunk {i}") for i in range(3)]
    embeddings = service.embed_chunks(chunks)

    assert len(embeddings) == 3
    assert mock_provider.embed_batch.call_count == 2


def test_embed_chunks_empty_input_raises(_set_env):
    """embed_chunks with empty list should raise ValueError."""
    reset_settings()
    service = create_embedding_service(
        embedding_provider=MagicMock(),
        settings=Settings(embedding_batch_size=2, embedding_dimensions=768),
    )

    with pytest.raises(ValueError, match="empty chunk list"):
        service.embed_chunks([])


def test_embed_chunks_empty_input_raises(_set_env):
    """embed_chunks with empty list should raise ValueError."""
    reset_settings()
    service = create_embedding_service(
        embedding_provider=MagicMock(),
        settings=Settings(embedding_batch_size=10, embedding_dimensions=768),
    )

    with pytest.raises(ValueError, match="empty chunk list"):
        service.embed_chunks([])


def test_embed_chunks_count_mismatch_raises(_set_env):
    """embed_chunks should raise if provider returns wrong count."""
    reset_settings()
    mock_provider = MagicMock()
    mock_provider.embed_batch.return_value = [[0.1]*768]  # Only 1 embedding for 2 chunks

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_batch_size=10, embedding_dimensions=768),
    )

    chunks = [make_chunk("a"), make_chunk("b")]
    with pytest.raises(EmbeddingProviderError, match="expected 2 embeddings, got 1"):
        service.embed_chunks(chunks)


def test_embed_chunks_dimension_mismatch_raises(_set_env):
    """embed_chunks should raise if embedding dimension is wrong."""
    reset_settings()
    mock_provider = MagicMock()
    mock_provider.embed_batch.return_value = [[0.1]*512]  # Wrong dimension

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_batch_size=2, embedding_dimensions=768),
    )

    chunks = [make_chunk("test")]
    with pytest.raises(EmbeddingProviderError, match="dimension"):
        service.embed_chunks(chunks)


def test_embed_query_preserves_order(_set_env):
    """embed_query should return single embedding."""
    reset_settings()
    mock_provider = MagicMock()
    mock_provider.embed_query.return_value = [0.1]*768

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_dimensions=768),
    )

    embedding = service.embed_query("test query")
    assert len(embedding) == 768
    assert embedding == [0.1]*768


def test_embed_query_empty_raises(_set_env):
    """embed_query with empty string should raise ValueError."""
    reset_settings()
    service = create_embedding_service(
        embedding_provider=MagicMock(),
        settings=Settings(embedding_dimensions=768),
    )

    with pytest.raises(ValueError, match="empty"):
        service.embed_query("")


def test_embed_queries_batch(_set_env):
    """embed_queries should work with multiple queries."""
    reset_settings()
    mock_provider = MagicMock()
    mock_provider.embed_queries.return_value = [[0.1]*768, [0.2]*768]

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_dimensions=768),
    )

    embeddings = service.embed_queries(["query 1", "query 2"])
    assert len(embeddings) == 2


def test_embed_queries_fallback(_set_env):
    """embed_queries should fall back to single queries if provider lacks embed_queries."""
    reset_settings()
    mock_provider = MagicMock()
    # Don't provide embed_queries method
    del mock_provider.embed_queries
    mock_provider.embed_query.side_effect = [[0.1]*768, [0.2]*768]

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_dimensions=768),
    )

    embeddings = service.embed_queries(["query 1", "query 2"])
    assert len(embeddings) == 2
    assert mock_provider.embed_query.call_count == 2


def test_provider_error_propagated(_set_env):
    """Provider errors should be wrapped and propagated."""
    reset_settings()
    mock_provider = MagicMock()
    mock_provider.embed_batch.side_effect = EmbeddingProviderError("Provider failed")

    service = create_embedding_service(
        embedding_provider=mock_provider,
        settings=Settings(embedding_batch_size=2, embedding_dimensions=768),
    )

    chunks = [make_chunk("test")]
    with pytest.raises(EmbeddingProviderError, match="Provider failed"):
        service.embed_chunks(chunks)