"""Unit tests for DenseRetriever (Milestone 3)."""

from unittest.mock import MagicMock

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import RetrievalError
from app.core.models import DocumentChunk, RetrievedChunk
from app.retrieval.dense_retriever import DenseRetriever, create_dense_retriever


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


def make_chunk(text: str = "test text", doc_id=None, chunk_index=0) -> DocumentChunk:
    from uuid import uuid4
    return DocumentChunk(
        chunk_id=uuid4(),
        document_id=doc_id or uuid4(),
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        text=text,
        approximate_token_count=10,
    )


def test_dense_retriever_creation(_set_env):
    """DenseRetriever should be created with valid dependencies."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_vector_store = MagicMock()
    retriever = create_dense_retriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )
    assert retriever is not None


def test_retrieve_calls_embedding_and_search(_set_env):
    """Retrieve should call embedding service and vector store."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    chunk = make_chunk("test chunk")
    mock_vector_store.search.return_value = [(chunk, 0.1)]  # (chunk, distance)

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    results = retriever.retrieve("test query")

    mock_embedding_service.embed_query.assert_called_once_with("test query")
    mock_vector_store.search.assert_called_once()
    assert len(results) == 1
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].chunk == chunk
    assert results[0].source == "dense"
    assert results[0].rank == 1


def test_retrieve_converts_distance_to_score_cosine(_set_env):
    """Cosine distance should be converted to similarity score."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    chunk = make_chunk("test")
    # ChromaDB cosine distance: 0 = identical, 2 = opposite
    mock_vector_store.search.return_value = [(chunk, 0.0), (chunk, 1.0), (chunk, 2.0)]

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=3, chroma_distance_metric="cosine"),
    )

    results = retriever.retrieve("test query")

    # Distance 0.0 -> score 1.0, 1.0 -> 0.0, 2.0 -> 0.0 (clamped)
    assert results[0].score == 1.0
    assert results[1].score == 0.0
    assert results[2].score == 0.0


def test_retrieve_converts_distance_to_score_l2(_set_env):
    """L2 distance should be converted to pseudo-similarity."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    chunk = make_chunk("test")
    # L2: 0 = identical, higher = more distant
    mock_vector_store.search.return_value = [(chunk, 0.0), (chunk, 1.0), (chunk, 4.0)]

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=3, chroma_distance_metric="l2"),
    )

    results = retriever.retrieve("test query")

    # 1/(1+d): 1.0, 0.5, 0.2
    assert results[0].score == 1.0
    assert results[1].score == 0.5
    assert results[2].score == 0.2


def test_retrieve_converts_distance_to_score_ip(_set_env):
    """Inner product distance (negative IP) should be converted."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    chunk = make_chunk("test")
    # IP: higher inner product = better match; ChromaDB returns negative IP as distance
    mock_vector_store.search.return_value = [(chunk, -1.0), (chunk, -0.5), (chunk, 0.0)]

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=3, chroma_distance_metric="ip"),
    )

    results = retriever.retrieve("test query")

    # -distance: 1.0, 0.5, 0.0
    assert results[0].score == 1.0
    assert results[1].score == 0.5
    assert results[2].score == 0.0


def test_retrieve_accepts_document_id_filter(_set_env):
    """Retrieve should pass document_id to vector store."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    mock_vector_store.search.return_value = []

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    from uuid import uuid4
    doc_id = uuid4()
    retriever.retrieve("test query", document_id=doc_id)

    mock_vector_store.search.assert_called_once()
    call_kwargs = mock_vector_store.search.call_args.kwargs
    assert call_kwargs["document_id"] == str(doc_id)


def test_retrieve_accepts_top_k_override(_set_env):
    """Retrieve should accept top_k override."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    mock_vector_store.search.return_value = []

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    retriever.retrieve("test query", top_k=20)

    mock_vector_store.search.assert_called_once()
    call_kwargs = mock_vector_store.search.call_args.kwargs
    assert call_kwargs["top_k"] == 20


def test_retrieve_empty_query_raises(_set_env):
    """Empty query should raise RetrievalError."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.side_effect = ValueError("Query text must not be empty")
    mock_vector_store = MagicMock()

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    with pytest.raises(RetrievalError):
        retriever.retrieve("")


def test_retrieve_embedding_failure_propagated(_set_env):
    """Embedding service failure should be wrapped in RetrievalError."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.side_effect = Exception("Embedding failed")

    mock_vector_store = MagicMock()

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    with pytest.raises(RetrievalError, match="Embedding failed"):
        retriever.retrieve("test query")


def test_retrieve_search_failure_propagated(_set_env):
    """Vector store search failure should be wrapped in RetrievalError."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    mock_vector_store.search.side_effect = Exception("Search failed")

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    with pytest.raises(RetrievalError, match="Search failed"):
        retriever.retrieve("test query")


def test_retrieve_ranks_results(_set_env):
    """Results from vector store are already ranked by similarity (best first)."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    # Vector store returns results already sorted by distance (best match first)
    chunk1 = make_chunk("chunk 1")  # best match - distance 0.1
    chunk2 = make_chunk("chunk 2")  # second best - distance 0.5
    chunk3 = make_chunk("chunk 3")  # third best - distance 0.9
    mock_vector_store.search.return_value = [
        (chunk1, 0.1),  # score 0.9 (best)
        (chunk2, 0.5),  # score 0.5
        (chunk3, 0.9),  # score 0.1
    ]

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=3, chroma_distance_metric="cosine"),
    )

    results = retriever.retrieve("test query")

    # Results should maintain vector store order (best first)
    assert results[0].chunk == chunk1
    assert results[1].chunk == chunk2
    assert results[2].chunk == chunk3
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[2].rank == 3
    assert results[0].score > results[1].score > results[2].score


def test_retrieve_preserves_chunk_metadata(_set_env):
    """RetrievedChunk should preserve all chunk metadata."""
    reset_settings()
    mock_embedding_service = MagicMock()
    mock_embedding_service.embed_query.return_value = [0.1]*768

    mock_vector_store = MagicMock()
    from uuid import uuid4
    doc_id = uuid4()
    chunk_id = uuid4()
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        chunk_index=42,
        page_start=3,
        page_end=5,
        text="test text with metadata",
        approximate_token_count=100,
    )
    mock_vector_store.search.return_value = [(chunk, 0.1)]

    retriever = DenseRetriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        settings=Settings(dense_top_k=5, chroma_distance_metric="cosine"),
    )

    results = retriever.retrieve("test query")

    assert len(results) == 1
    rc = results[0]
    assert rc.chunk.chunk_id == chunk_id
    assert rc.chunk.document_id == doc_id
    assert rc.chunk.chunk_index == 42
    assert rc.chunk.page_start == 3
    assert rc.chunk.page_end == 5
    assert rc.chunk.text == "test text with metadata"
    assert rc.chunk.approximate_token_count == 100