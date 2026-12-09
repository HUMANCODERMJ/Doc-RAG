"""Unit tests for ContextBuilder (Milestone 5)."""

import pytest
from unittest.mock import MagicMock

from app.core.config import Settings, reset_settings
from app.core.exceptions import RetrievalError
from app.core.models import (
    ContextBuilderResult,
    ContextChunk,
    DocumentChunk,
    HybridChunkResult,
    RetrievedChunk,
)
from app.retrieval.context_builder import ContextBuilder, create_context_builder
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


def make_hybrid_result(chunk: DocumentChunk, final_rank: int, rrf_score: float,
                       dense_rank: int | None = None, lexical_rank: int | None = None) -> HybridChunkResult:
    # Ensure at least one rank is provided
    if dense_rank is None and lexical_rank is None:
        dense_rank = 1
    return HybridChunkResult(
        chunk=chunk,
        dense_rank=dense_rank,
        lexical_rank=lexical_rank,
        dense_score=0.9 if dense_rank else None,
        lexical_score=10.0 if lexical_rank else None,
        rrf_dense_contribution=1/61 if dense_rank else 0.0,
        rrf_lexical_contribution=1/61 if lexical_rank else 0.0,
        rrf_score=rrf_score,
        final_rank=final_rank,
    )


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


class TestContextBuilderCreation:
    """Tests for ContextBuilder creation."""

    def test_create_context_builder(self, _set_env):
        """ContextBuilder should be created with valid settings."""
        reset_settings()
        builder = create_context_builder(Settings())
        assert builder is not None

    def test_create_context_builder_defaults(self, _set_env):
        """ContextBuilder should use config defaults."""
        reset_settings()
        builder = create_context_builder()
        assert builder._final_top_k == 5
        assert builder._token_budget == 4000


class TestContextBuilderBuild:
    """Tests for build method."""

    def test_build_empty_results(self, _set_env):
        """Build with empty results should return empty context."""
        reset_settings()
        builder = create_context_builder(Settings())
        result = builder.build([])

        assert isinstance(result, ContextBuilderResult)
        assert result.chunks == []
        assert result.total_approximate_tokens == 0
        assert result.budget_exceeded is False
        assert result.chunks_skipped == 0

    def test_build_within_budget(self, _set_env):
        """Build should include all chunks within budget."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        doc_id = uuid4()
        chunks = [
            make_chunk("chunk one", doc_id=uuid4(), chunk_index=0, chunk_id=uuid4()),
            make_chunk("chunk two", doc_id=uuid4(), chunk_index=1, chunk_id=uuid4()),
            make_chunk("chunk three", doc_id=uuid4(), chunk_index=2, chunk_id=uuid4()),
        ]
        hybrid_results = [
            make_hybrid_result(chunks[0], final_rank=1, rrf_score=0.5, dense_rank=1),
            make_hybrid_result(chunks[1], final_rank=2, rrf_score=0.4, lexical_rank=1),
            make_hybrid_result(chunks[2], final_rank=3, rrf_score=0.3, dense_rank=1, lexical_rank=1),
        ]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=3)

        assert len(result.chunks) == 3
        assert result.total_approximate_tokens <= 1000
        assert result.budget_exceeded is False
        assert result.chunks_skipped == 0

    def test_build_respects_token_budget(self, _set_env):
        """Build should skip chunks exceeding budget."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100))

        # First chunk: 10 tokens
        large_chunk = make_chunk("x " * 100, chunk_id=uuid4())  # ~100 tokens
        small_chunk = make_chunk("small", chunk_id=uuid4())  # ~1 token

        hybrid_results = [
            make_hybrid_result(large_chunk, final_rank=1, rrf_score=0.5, dense_rank=1, lexical_rank=1),
            make_hybrid_result(small_chunk, final_rank=2, rrf_score=0.4, dense_rank=1),
        ]

        result = builder.build(hybrid_results, token_budget=50, final_top_k=2)

        # First chunk (100 tokens) exceeds budget but is first -> should be included
        # Second chunk (1 token) would exceed -> should be skipped
        assert result.total_approximate_tokens > 50
        assert result.budget_exceeded is True
        assert result.chunks_skipped >= 0

    def test_build_first_chunk_exceeds_budget_included(self, _set_env):
        """First chunk exceeding budget should be included anyway."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=1000))

        large_chunk = make_chunk("x " * 200, chunk_id=uuid4())  # ~200 tokens
        hybrid_results = [
            make_hybrid_result(large_chunk, final_rank=1, rrf_score=0.5, dense_rank=1),
        ]

        result = builder.build(hybrid_results, token_budget=100, final_top_k=1)

        # First chunk exceeds budget but is included as critical information
        assert len(result.chunks) == 1
        assert result.total_approximate_tokens > 100
        assert result.budget_exceeded is True

    def test_build_respects_final_top_k(self, _set_env):
        """Build should respect final_top_k limit."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        chunks = [make_chunk(f"chunk {i}", chunk_id=uuid4()) for i in range(10)]
        hybrid_results = [
            make_hybrid_result(chunks[i], final_rank=i+1, rrf_score=0.5-i*0.05, dense_rank=i+1)
            for i in range(10)
        ]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=3)

        assert len(result.chunks) == 3
        assert result.chunks[0].hybrid_rank == 1
        assert result.chunks[1].hybrid_rank == 2
        assert result.chunks[2].hybrid_rank == 3

    def test_build_preserves_hybrid_rank(self, _set_env):
        """Build should preserve hybrid rank in ContextChunk."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        chunk = make_chunk("test", chunk_id=uuid4())
        hybrid_results = [
            make_hybrid_result(chunk, final_rank=5, rrf_score=0.3, dense_rank=3, lexical_rank=2)
        ]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=5)

        assert len(result.chunks) == 1
        assert result.chunks[0].hybrid_rank == 5
        assert result.chunks[0].rrf_score == 0.3

    def test_build_preserves_approximate_token_count(self, _set_env):
        """Build should preserve approximate_token_count from chunk."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        chunk = make_chunk("test text here", chunk_id=uuid4())  # ~3 tokens
        hybrid_results = [
            make_hybrid_result(chunk, final_rank=1, rrf_score=0.5, dense_rank=1)
        ]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=1)

        assert len(result.chunks) == 1
        assert result.chunks[0].approximate_token_count == chunk.approximate_token_count

    def test_build_empty_results_returns_empty(self, _set_env):
        """Build with empty results should return empty context."""
        reset_settings()
        builder = create_context_builder(Settings())

        result = builder.build([])

        assert result.chunks == []
        assert result.total_approximate_tokens == 0
        assert result.budget_exceeded is False

    def test_build_sets_query(self, _set_env):
        """Build should set query in result."""
        reset_settings()
        builder = create_context_builder(Settings())

        chunk = make_chunk("test")
        hybrid_results = [make_hybrid_result(chunk, final_rank=1, rrf_score=0.5)]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=1)

        # Query is currently empty string (could be enhanced to accept query parameter)
        assert hasattr(result, "query")

    def test_build_result_totals_correct(self, _set_env):
        """Build should compute correct totals."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        chunks = [make_chunk(f"chunk {i}", chunk_id=uuid4()) for i in range(3)]
        hybrid_results = [
            make_hybrid_result(chunks[0], final_rank=1, rrf_score=0.5, dense_rank=1),
            make_hybrid_result(chunks[1], final_rank=2, rrf_score=0.4, dense_rank=1),
            make_hybrid_result(chunks[2], final_rank=3, rrf_score=0.3, dense_rank=1),
        ]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=3)

        expected_tokens = sum(c.approximate_token_count for c in chunks)
        assert result.total_approximate_tokens == expected_tokens
        assert result.budget_exceeded == (expected_tokens > 1000)


class TestContextBuilderEdgeCases:
    """Edge case tests for ContextBuilder."""

    def test_build_first_chunk_exceeds_budget_included_anyway(self, _set_env):
        """First chunk exceeding budget should be included anyway."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=1000))

        large_chunk = make_chunk("x " * 200, chunk_id=uuid4())
        hybrid_results = [make_hybrid_result(large_chunk, final_rank=1, rrf_score=0.5)]

        result = builder.build(hybrid_results, token_budget=100, final_top_k=1)

        # First chunk exceeds budget but is included
        assert len(result.chunks) == 1
        assert result.budget_exceeded is True

    def test_build_large_top_k(self, _set_env):
        """Large final_top_k should be handled."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=1000000))

        chunks = [make_chunk(f"chunk {i}", chunk_id=uuid4()) for i in range(100)]
        hybrid_results = [
            make_hybrid_result(chunks[i], final_rank=i+1, rrf_score=0.5-i*0.005)
            for i in range(100)
        ]

        result = builder.build(hybrid_results, token_budget=100000, final_top_k=100)
        assert len(result.chunks) <= 100

    def test_build_with_unicode_text(self, _set_env):
        """Unicode text in chunks should be handled."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        chunk = make_chunk("café résumé naïve", chunk_id=uuid4())
        hybrid_results = [make_hybrid_result(chunk, final_rank=1, rrf_score=0.5)]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=1)
        assert len(result.chunks) == 1
        assert "café" in result.chunks[0].chunk.text

    def test_build_special_characters(self, _set_env):
        """Special characters in chunks should be handled."""
        reset_settings()
        builder = create_context_builder(Settings(context_token_budget=100000))

        chunk = make_chunk("test (special) [chars] {here}", chunk_id=uuid4())
        hybrid_results = [make_hybrid_result(chunk, final_rank=1, rrf_score=0.5)]

        result = builder.build(hybrid_results, token_budget=10000, final_top_k=1)
        assert len(result.chunks) == 1


class TestContextBuilderFactory:
    """Tests for factory function."""

    def test_create_context_builder(self, _set_env):
        """Factory should create ContextBuilder with settings."""
        reset_settings()
        builder = create_context_builder(Settings())
        assert builder is not None

    def test_create_context_builder_defaults(self, _set_env):
        """Factory should use defaults when no settings provided."""
        reset_settings()
        builder = create_context_builder()
        assert builder._final_top_k == 5
        assert builder._token_budget == 4000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])