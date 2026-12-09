"""Unit tests for HybridRetriever (Milestone 5)."""

import pytest
from unittest.mock import MagicMock

from app.core.config import Settings, reset_settings
from app.core.exceptions import RetrievalError
from app.core.models import DocumentChunk, RetrievedChunk
from app.retrieval.hybrid_retriever import HybridRetriever, create_hybrid_retriever
from app.retrieval.rrf import create_rrf
from uuid import uuid4, UUID


def make_chunk(text: str = "test", doc_id=None, chunk_id=None, chunk_index=0) -> DocumentChunk:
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


def make_dense_result(chunk: DocumentChunk, rank: int, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, source="dense", rank=rank, score=score)


def make_lexical_result(chunk: DocumentChunk, rank: int, score: float = 10.0) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, source="lexical", rank=rank, score=score)


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


class TestHybridRetrieverCreation:
    """Tests for HybridRetriever creation."""

    def test_create_hybrid_retriever(self, _set_env):
        """HybridRetriever should be created with valid dependencies."""
        reset_settings()
        settings = Settings()
        dense = MagicMock()
        lexical = MagicMock()
        rrf = MagicMock()
        retriever = create_hybrid_retriever(dense, lexical, rrf, settings)
        assert retriever is not None

    def test_create_hybrid_retriever_auto_deps(self, _set_env):
        """Factory should create missing dependencies."""
        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        assert retriever is not None


class TestHybridRetrieverSearch:
    """Tests for hybrid retrieval."""

    def test_retrieve_basic(self, _set_env):
        """Basic hybrid retrieval should work."""
        reset_settings()
        doc_id = uuid4()

        # Create mock chunks
        chunk1 = make_chunk("dense only", doc_id=doc_id, chunk_index=0)
        chunk2 = make_chunk("both", doc_id=doc_id, chunk_index=1)
        chunk3 = make_chunk("lexical only", doc_id=doc_id, chunk_index=2)

        # Mock dense retriever
        dense = MagicMock()
        dense.retrieve.return_value = [
            make_dense_result(chunk1, rank=1, score=0.9),
            make_dense_result(chunk2, rank=2, score=0.8),
        ]

        # Mock lexical retriever
        lexical = MagicMock()
        lexical.retrieve.return_value = [
            make_lexical_result(chunk2, rank=1, score=10.0),
            make_lexical_result(chunk3, rank=2, score=8.0),
        ]


        # Use real RRF
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())

        # Replace internals
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("test query", final_top_k=5)

        dense.retrieve.assert_called_once()
        lexical.retrieve.assert_called_once()
        assert len(results) == 3
        # Result ranked by RRF score: chunk2 (both), chunk1 (dense), chunk3 (lexical)
        assert results[0].chunk.chunk_index == 1  # chunk2
        assert results[1].chunk.chunk_index == 0  # chunk1
        assert results[2].chunk.chunk_index == 2  # chunk3

    def test_retrieve_with_document_filter(self, _set_env):
        """Hybrid retrieval should respect document_id filter."""
        reset_settings()
        doc1 = uuid4()
        doc2 = uuid4()

        dense = MagicMock()
        dense.retrieve.return_value = [
            make_dense_result(make_chunk("doc1 content", doc_id=uuid4(), chunk_index=0), rank=1),
        ]

        lexical = MagicMock()
        lexical.retrieve.return_value = [
            make_lexical_result(make_chunk("doc2 content", doc_id=uuid4(), chunk_index=0), rank=1),
        ]

        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("test", document_id=doc1)

        # Use mock's call_args to check the call
        call_dense = dense.retrieve.call_args
        call_lexical = lexical.retrieve.call_args

        # Check query parameter (keyword argument 'query')
        assert call_dense.kwargs['query'] == "test"
        assert call_lexical.kwargs['query'] == "test"

        # Check document_id matches
        assert call_dense.kwargs['document_id'] == doc1
        assert call_lexical.kwargs['document_id'] == doc1

        # Check top_k
        assert call_dense.kwargs['top_k'] == 10
        assert call_lexical.kwargs['top_k'] == 10

    def test_retrieve_top_k_override(self, _set_env):
        """Hybrid retrieval should accept top_k overrides."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []

        lexical = MagicMock()
        lexical.retrieve.return_value = []

        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        retriever.retrieve("test", dense_top_k=20, lexical_top_k=15, final_top_k=3)

        dense.retrieve.assert_called_once()
        # Should pass the upper bound to retrievers
        call_args = dense.retrieve.call_args
        assert call_args.kwargs.get('top_k') == 20 or call_args.args[1] == 20

    def test_retrieve_empty_query(self, _set_env):
        """Empty query should return empty results."""
        reset_settings()
        dense = MagicMock()
        lexical = MagicMock()
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("")
        assert results == []
        results = retriever.retrieve("   ")
        assert results == []

    def test_retrieve_no_matches(self, _set_env):
        """No matching terms should return empty list."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []

        lexical = MagicMock()
        lexical.retrieve.return_value = []

        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("unrelated term")
        assert results == []


class TestHybridRetrieverFailure:
    """Tests for failure handling."""

    def test_dense_failure_raises(self, _set_env):
        """Dense retrieval failure should raise RetrievalError."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.side_effect = RetrievalError("Dense failed")

        lexical = MagicMock()
        lexical.retrieve.return_value = []

        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        with pytest.raises(RetrievalError, match="Dense failed"):
            retriever.retrieve("test")

    def test_lexical_failure_raises(self, _set_env):
        """Lexical retrieval failure should raise RetrievalError."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []

        lexical = MagicMock()
        lexical.retrieve.side_effect = RetrievalError("Lexical failed")

        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        with pytest.raises(RetrievalError, match="Lexical failed"):
            retriever.retrieve("test")

    def test_rrf_failure_raises(self, _set_env):
        """RRF fusion failure should raise RetrievalError."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []

        lexical = MagicMock()
        lexical.retrieve.return_value = []

        rrf = MagicMock()
        rrf.fuse.side_effect = Exception("RRF failed")

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf

        with pytest.raises(RetrievalError, match="RRF failed"):
            retriever.retrieve("test")


class TestHybridRetrieverEdgeCases:
    """Edge case tests."""

    def test_retrieve_with_unicode_query(self, _set_env):
        """Unicode query should work."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []
        lexical = MagicMock()
        lexical.retrieve.return_value = []
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("café résumé")
        assert results == []

    def test_retrieve_special_characters(self, _set_env):
        """Special characters in query should be handled."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []
        lexical = MagicMock()
        lexical.retrieve.return_value = []
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("test (special) chars")
        assert results == []

    def test_large_top_k(self, _set_env):
        """Large top_k should be handled."""
        reset_settings()
        dense = MagicMock()
        lexical = MagicMock()
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        retriever.retrieve("test", final_top_k=1000)
        # Should not crash

    def test_retrieve_technical_terms(self, _set_env):
        """Technical terms should work."""
        reset_settings()
        dense = MagicMock()
        dense.retrieve.return_value = []
        lexical = MagicMock()
        lexical.retrieve.return_value = []
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf_obj = ReciprocalRankFusion(k=60)

        retriever = create_hybrid_retriever(settings=Settings())
        retriever._dense_retriever = dense
        retriever._lexical_retriever = lexical
        retriever._rrf = rrf_obj

        results = retriever.retrieve("gemini-embedding-001 API_KEY")
        dense.retrieve.assert_called_once()
        lexical.retrieve.assert_called_once()


class TestHybridRetrieverFactory:
    """Tests for factory function."""

    def test_create_hybrid_retriever_creates_dependencies(self, _set_env):
        """Factory should create missing dependencies."""
        reset_settings()
        retriever = create_hybrid_retriever(settings=Settings())
        assert retriever._dense_retriever is not None
        assert retriever._lexical_retriever is not None
        assert retriever._rrf is not None

    def test_create_hybrid_retriever_with_explicit_args(self, _set_env):
        """Factory should use explicit args when provided."""
        reset_settings()
        dense = MagicMock()
        lexical = MagicMock()
        from app.retrieval.rrf import ReciprocalRankFusion
        rrf = ReciprocalRankFusion(k=60)
        retriever = create_hybrid_retriever(
            dense_retriever=dense,
            lexical_retriever=lexical,
            rrf=rrf,
            settings=Settings(),
        )
        assert retriever._dense_retriever is dense
        assert retriever._lexical_retriever is lexical
        assert retriever._rrf is rrf


if __name__ == "__main__":
    pytest.main([__file__, "-v"])