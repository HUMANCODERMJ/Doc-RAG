"""Unit tests for LexicalRetriever (Milestone 4)."""

from uuid import uuid4, UUID

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import RetrievalError
from app.core.models import DocumentChunk
from app.retrieval.bm25_index import BM25Index, create_bm25_index
from app.retrieval.lexical_retriever import LexicalRetriever, create_lexical_retriever


def make_chunk(
    text: str = "test text",
    doc_id: UUID | None = None,
    chunk_id: UUID | None = None,
    chunk_index: int = 0,
) -> DocumentChunk:
    """Helper to create a test DocumentChunk."""
    return DocumentChunk(
        chunk_id=chunk_id or uuid4(),
        document_id=doc_id or uuid4(),
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        text=text,
        approximate_token_count=len(text.split()),
    )


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


@pytest.fixture
def bm25_settings():
    reset_settings()
    return Settings(
        bm25_k1=1.5,
        bm25_b=0.75,
        bm25_top_k=5,
    )


@pytest.fixture
def bm25_index(bm25_settings):
    index = BM25Index(settings=bm25_settings)
    return index


class TestLexicalRetrieverCreation:
    """Tests for LexicalRetriever creation and initialization."""

    def test_create_retriever(self, bm25_index, bm25_settings):
        """Retriever should be created with valid dependencies."""
        retriever = create_lexical_retriever(bm25_index, bm25_settings)
        assert retriever is not None
        assert retriever._bm25_index is bm25_index

    def test_create_retriever_auto_index(self, bm25_settings):
        """Factory should create index if not provided."""
        retriever = create_lexical_retriever(settings=bm25_settings)
        assert retriever is not None
        assert retriever._bm25_index is not None

    def test_retriever_is_lexical_search_provider(self, bm25_index, bm25_settings):
        """LexicalRetriever should implement LexicalSearchProvider."""
        from app.core.interfaces import LexicalSearchProvider
        retriever = create_lexical_retriever(bm25_index, bm25_settings)
        # Should have the required methods
        assert hasattr(retriever, "add_chunks")
        assert hasattr(retriever, "search")
        assert hasattr(retriever, "remove_document")


class TestLexicalRetrieverSearch:
    """Tests for the retrieve method."""

    def test_retrieve_basic(self, bm25_index, bm25_settings):
        """Basic retrieval should work."""
        retriever = LexicalRetriever(bm25_index, bm25_settings)
        doc_id = uuid4()
        bm25_index.add_chunks([
            make_chunk("quick brown fox", doc_id=doc_id, chunk_index=0),
            make_chunk("lazy dog sleeps", doc_id=doc_id, chunk_index=1),
        ])

        results = retriever.retrieve("fox", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.text == "quick brown fox"
        assert results[0].source == "lexical"
        assert results[0].rank == 1
        assert results[0].score > 0

    def test_retrieve_multiple_results(self, bm25_index, bm25_settings):
        """Retrieval should return multiple results ranked by score."""
        retriever = LexicalRetriever(bm25_index, bm25_settings)
        doc_id = uuid4()
        bm25_index.add_chunks([
            make_chunk("fox fox fox fox fox", doc_id=doc_id, chunk_index=0),  # 5 "fox"
            make_chunk("a fox runs", doc_id=doc_id, chunk_index=1),  # 1 "fox"
            make_chunk("the fox jumps", doc_id=doc_id, chunk_index=2),  # 1 "fox"
        ])

        results = retriever.retrieve("fox", top_k=5)
        assert len(results) == 3
        # Should be ranked by score (more "fox" = higher score)
        assert results[0].chunk.chunk_index == 0
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[2].rank == 3
        # First chunk has more TF so should score higher
        # Second and third have same TF and length, so scores can be equal
        assert results[0].score >= results[1].score
        assert results[0].score > results[2].score  # First significantly higher

    def test_retrieve_with_document_filter(self, bm25_index, bm25_settings):
        """Retrieval should respect document_id filter."""
        retriever = LexicalRetriever(bm25_index, bm25_settings)
        doc1 = uuid4()
        doc2 = uuid4()
        bm25_index.add_chunks([
            make_chunk("cat dog", doc_id=doc1, chunk_index=0),
            make_chunk("cat mouse", doc_id=doc2, chunk_index=0),
        ])

        # Search within doc1 only
        results = retriever.retrieve("cat", document_id=doc1, top_k=5)
        assert len(results) == 1
        assert results[0].chunk.document_id == doc1
        assert results[0].chunk.text == "cat dog"

        # Search within doc2 only
        results = retriever.retrieve("cat", document_id=doc2, top_k=5)
        assert len(results) == 1
        assert results[0].chunk.document_id == doc2
        assert results[0].chunk.text == "cat mouse"

    def test_retrieve_top_k_override(self, bm25_settings):
        """Retrieval should accept top_k override."""
        retriever = LexicalRetriever(
            BM25Index(settings=bm25_settings),
            bm25_settings,
        )
        doc_id = uuid4()
        bm25_index = BM25Index(settings=bm25_settings)
        retriever = LexicalRetriever(bm25_index, bm25_settings)
        bm25_index.add_chunks([
            make_chunk("text one", doc_id=doc_id, chunk_index=0),
            make_chunk("text two", doc_id=doc_id, chunk_index=1),
            make_chunk("text three", doc_id=doc_id, chunk_index=2),
        ])

        results = retriever.retrieve("text", top_k=2)
        assert len(results) == 2
        assert results[0].rank == 1
        assert results[1].rank == 2

    def test_retrieve_empty_query(self, bm25_index, bm25_settings):
        """Empty query should return empty list."""
        retriever = LexicalRetriever(bm25_index, bm25_settings)
        results = retriever.retrieve("")
        assert results == []

        results = retriever.retrieve("   ")
        assert results == []

    def test_retrieve_no_matches(self, bm25_settings):
        """No matching terms should return empty list."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("hello world")])

        retriever = LexicalRetriever(index, bm25_settings)
        results = retriever.retrieve("unrelated term")
        assert results == []

    def test_retrieve_preserves_chunk_metadata(self, bm25_settings):
        """Retrieved chunks should preserve all metadata."""
        retriever = LexicalRetriever(
            BM25Index(settings=bm25_settings), bm25_settings
        )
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
        retriever._bm25_index.add_chunks([chunk])

        results = retriever.retrieve("test", top_k=5)
        assert len(results) == 1
        rc = results[0]
        assert rc.chunk.chunk_id == chunk_id
        assert rc.chunk.document_id == doc_id
        assert rc.chunk.chunk_index == 42
        assert rc.chunk.page_start == 3
        assert rc.chunk.page_end == 5
        assert rc.chunk.text == "test text with metadata"
        assert rc.chunk.approximate_token_count == 100

    def test_retrieve_source_is_lexical(self, bm25_index, bm25_settings):
        """Retrieved chunks should have source='lexical'."""
        retriever = LexicalRetriever(bm25_index, bm25_settings)
        bm25_index.add_chunks([make_chunk("test")])
        results = retriever.retrieve("test")
        assert results[0].source == "lexical"

    def test_retrieve_is_case_insensitive(self, bm25_settings):
        """Retrieval should be case-insensitive."""
        index = create_bm25_index(settings=bm25_settings)
        index.add_chunks([make_chunk("Hello World")])

        retriever = LexicalRetriever(index, bm25_settings)
        results_lower = retriever.retrieve("hello")
        results_upper = retriever.retrieve("HELLO")
        results_mixed = retriever.retrieve("HeLlO")

        assert len(results_lower) == 1
        assert len(results_upper) == 1
        assert len(results_mixed) == 1
        # Scores should be identical (same underlying index)
        assert abs(results_lower[0].score - results_upper[0].score) < 1e-10


class TestLexicalRetrieverInterface:
    """Tests for LexicalSearchProvider interface implementation."""

    def test_add_chunks(self, bm25_settings):
        """add_chunks should delegate to BM25 index."""
        retriever = create_lexical_retriever(settings=bm25_settings)
        retriever.add_chunks([make_chunk("test")])
        assert retriever._bm25_index.stats["num_chunks"] == 1

    def test_search_raw(self, bm25_settings):
        """Raw search method should return (chunk, score) tuples."""
        index = create_bm25_index(settings=bm25_settings)
        retriever = LexicalRetriever(index, bm25_settings)
        index.add_chunks([make_chunk("test text")])

        results = retriever.search("test", top_k=5)
        assert len(results) == 1
        assert isinstance(results[0], tuple)
        assert len(results[0]) == 2
        assert results[0][1] > 0

    def test_remove_document(self, bm25_settings):
        """remove_document should delegate to BM25 index."""
        retriever = create_lexical_retriever(settings=bm25_settings)
        doc_id = uuid4()
        retriever._bm25_index.add_chunks([make_chunk("test", doc_id=doc_id)])
        retriever.remove_document(str(doc_id))
        assert retriever._bm25_index.stats["num_chunks"] == 0

    def test_implements_lexical_search_provider(self, bm25_settings):
        """LexicalRetriever should satisfy LexicalSearchProvider protocol."""
        from app.core.interfaces import LexicalSearchProvider
        retriever = create_lexical_retriever(settings=bm25_settings)
        assert isinstance(retriever, LexicalSearchProvider)


class TestLexicalRetrieverEdgeCases:
    """Edge case tests for LexicalRetriever."""

    def test_retrieve_with_unicode(self, bm25_settings):
        """Unicode text in query should work."""
        index = create_bm25_index(settings=bm25_settings)
        index.add_chunks([make_chunk("café résumé")])

        retriever = LexicalRetriever(index, bm25_settings)
        results = retriever.retrieve("café")
        assert len(results) == 1

    def test_retrieve_special_characters(self, bm25_settings):
        """Special characters in query should be handled."""
        index = create_bm25_index(settings=bm25_settings)
        index.add_chunks([make_chunk("test (special) chars")])

        retriever = LexicalRetriever(index, bm25_settings)
        results = retriever.retrieve("special")
        assert len(results) == 1

    def test_large_top_k(self, bm25_settings):
        """Large top_k should return all available results."""
        index = create_bm25_index(settings=bm25_settings)
        index.add_chunks([make_chunk(f"text {i}") for i in range(5)])
        retriever = LexicalRetriever(index, bm25_settings)

        results = retriever.retrieve("text", top_k=100)
        assert len(results) == 5

    def test_retrieve_technical_terms(self, bm25_settings):
        """Technical terms in query should match indexed chunks."""
        index = create_bm25_index(settings=bm25_settings)
        index.add_chunks([
            make_chunk("The gemini-embedding-001 model uses API_KEY"),
            make_chunk("PostgreSQL database connection"),
        ])
        retriever = LexicalRetriever(index, bm25_settings)

        results = retriever.retrieve("gemini-embedding-001")
        assert len(results) == 1
        assert "gemini-embedding-001" in results[0].chunk.text

        results = retriever.retrieve("API_KEY")
        assert len(results) == 1

        results = retriever.retrieve("PostgreSQL")
        assert len(results) == 1