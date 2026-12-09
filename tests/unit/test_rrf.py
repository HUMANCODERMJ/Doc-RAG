"""Unit tests for Reciprocal Rank Fusion (RRF) implementation (Milestone 5)."""

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import RetrievalError
from app.core.models import DocumentChunk, RetrievedChunk
from app.retrieval.rrf import (
    ReciprocalRankFusion,
    RRFContribution,
    RRFChunkInfo,
    create_rrf,
)
from uuid import UUID, uuid4


def make_chunk(text: str = "test text", doc_id=None, chunk_id=None, chunk_index=0) -> DocumentChunk:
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


def make_retrieved_chunk(text: str = "test", doc_id=None, chunk_id=None, chunk_index=0, score=1.0, source: str = "dense", rank: int = 1) -> RetrievedChunk:
    """Helper to create a mock RetrievedChunk."""
    chunk = make_chunk(text, doc_id, chunk_id, chunk_index)
    return RetrievedChunk(
        chunk=chunk,
        source=source,
        rank=rank,
        score=score,
    )


def make_lexical_result(chunk: DocumentChunk, rank: int = 1, score: float = 10.0) -> RetrievedChunk:
    """Helper to create a mock RetrievedChunk with lexical source."""
    return RetrievedChunk(
        chunk=chunk,
        source="lexical",
        rank=rank,
        score=score,
    )


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


class TestRRFComponents:
    """Tests for RRF component classes."""

    def test_rrf_contribution_creation(self):
        """RRFContribution should be created with valid rank."""
        contrib = RRFContribution(rank=1, score=0.9)
        assert contrib.rank == 1
        assert contrib.score == 0.9
        assert contrib.contribution == 0.0  # Computed later

    def test_rrf_contribution_invalid_rank(self):
        """RRFContribution should reject rank < 1."""
        with pytest.raises(ValueError, match="rank must be >= 1"):
            RRFContribution(rank=0, score=1.0)

    def test_rrf_chunk_info_properties(self, _set_env):
        """RRFChunkInfo should compute properties correctly."""
        chunk = make_chunk("test text")
        info = RRFChunkInfo(
            chunk=chunk,
            dense=RRFContribution(rank=2, score=0.9, contribution=1/62),
            lexical=RRFContribution(rank=5, score=0.8, contribution=1/65),
        )
        assert info.rrf_score == 1/62 + 1/65
        assert info.dense_rank == 2
        assert info.lexical_rank == 5
        assert info.has_dense is True
        assert info.has_lexical is True

    def test_rrf_chunk_info_missing_dense(self, _set_env):
        """RRFChunkInfo should handle missing dense gracefully."""
        chunk = make_chunk("test text")
        info = RRFChunkInfo(chunk=chunk, lexical=RRFContribution(rank=1, score=0.9, contribution=1/61))
        assert info.dense_rank is None
        assert info.lexical_rank == 1
        assert info.has_dense is False
        assert info.has_lexical is True


class TestReciprocalRankFusion:
    """Tests for ReciprocalRankFusion class."""

    def test_rrf_creation(self, _set_env):
        """RRF should be created with default k."""
        reset_settings()
        rrf = ReciprocalRankFusion()
        assert rrf.k == 60

    def test_rrf_creation_custom_k(self):
        """RRF should accept custom k."""
        rrf = ReciprocalRankFusion(k=100)
        assert rrf.k == 100

    def test_rrf_invalid_k(self):
        """RRF should reject k < 1."""
        with pytest.raises(ValueError, match="RRF constant k must be >= 1"):
            ReciprocalRankFusion(k=0)

    def test_rrf_creation_from_factory(self, _set_env):
        """create_rrf should create RRF with settings."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=50))
        assert rrf.k == 50


class TestRRFBasic:
    """Tests for basic RRF fusion behavior."""

    def test_fuse_both_systems(self, _set_env):
        """Fusing results from both systems should combine scores."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()

        # Create shared chunks that will appear in both results
        chunk1 = make_retrieved_chunk("chunk 1", doc_id, chunk_index=0, score=0.9)
        chunk2 = make_retrieved_chunk("chunk 2", doc_id, chunk_index=1, score=0.8)
        # chunk3 only in lexical
        chunk3 = make_chunk("chunk 3", doc_id, chunk_index=2)
        chunk3_lexical = make_lexical_result(chunk3, rank=2, score=8.0)

        dense_results = [chunk1, chunk2]
        lexical_results = [
            make_lexical_result(chunk2.chunk, rank=1, score=10.0),
            chunk3_lexical,
        ]

        results = rrf.fuse(dense_results, lexical_results)

        assert len(results) == 3
        # chunk 2 appears in both -> highest score
        assert results[0].chunk.chunk_id == chunk2.chunk.chunk_id
        assert results[0].dense_rank == 2
        assert results[0].lexical_rank == 1
        assert results[0].rrf_score > 0

    def test_fuse_only_dense(self, _set_env):
        """Fusion should work with only dense results."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()
        dense_results = [
            make_retrieved_chunk("chunk 1", doc_id, chunk_index=0, score=0.9),
            make_retrieved_chunk("chunk 2", doc_id, chunk_index=1, score=0.8),
        ]
        lexical_results = []

        results = rrf.fuse(dense_results, lexical_results)

        assert len(results) == 2
        assert results[0].chunk.chunk_index == 0
        assert results[0].dense_rank == 1
        assert results[0].lexical_rank is None
        assert results[0].rrf_score == 1/61  # 1/(60+1)

    def test_fuse_only_lexical(self, _set_env):
        """Fusion should work with only lexical results."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()
        dense_results = []
        lexical_results = [
            make_retrieved_chunk("chunk 1", doc_id, chunk_index=0, score=10.0),
            make_retrieved_chunk("chunk 2", doc_id, chunk_index=1, score=8.0),
        ]

        results = rrf.fuse(dense_results, lexical_results)

        assert len(results) == 2
        assert results[0].chunk.chunk_index == 0
        assert results[0].dense_rank is None
        assert results[0].lexical_rank == 1

    def test_fuse_empty_both(self, _set_env):
        """Fusion with empty result lists should return empty."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        results = rrf.fuse([], [])
        assert results == []

    def test_fuse_same_chunk_different_sources(self, _set_env):
        """Same chunk appearing in both systems should sum contributions."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()

        # Chunk A at rank 1 in dense, rank 2 in lexical
        # Chunk B at rank 2 in dense, rank 1 in lexical
        chunk_a_id = UUID("11111111-1111-1111-1111-111111111111")
        chunk_b_id = UUID("22222222-2222-2222-2222-222222222222")

        dense_results = [
            make_retrieved_chunk("chunk a", doc_id, chunk_id=chunk_a_id, chunk_index=0, score=0.9),
            make_retrieved_chunk("chunk b", doc_id, chunk_id=chunk_b_id, chunk_index=1, score=0.8),
        ]
        lexical_results = [
            make_retrieved_chunk("chunk b", doc_id, chunk_id=chunk_b_id, chunk_index=1, score=10.0),
            make_retrieved_chunk("chunk a", doc_id, chunk_id=chunk_a_id, chunk_index=0, score=9.0),
        ]

        results = rrf.fuse(dense_results, lexical_results)

        # Both chunks appear in both systems
        # Chunk A: 1/(60+1) + 1/(60+2) = 1/61 + 1/62
        # Chunk B: 1/(60+2) + 1/(60+1) = 1/62 + 1/61
        # Same total score! Should be tie-broken by chunk_id
        assert len(results) == 2
        # chunk_a_id < chunk_b_id (111... < 222...), so chunk_a should come first
        # But they have the SAME total RRF score!
        assert abs(results[0].rrf_score - results[1].rrf_score) < 1e-10
        assert results[0].chunk.chunk_id == UUID("11111111-1111-1111-1111-111111111111")

    def test_fuse_only_one_system_results(self, _set_env):
        """Only one system should contribute if chunk only there."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()
        chunk_a = make_retrieved_chunk("chunk a", doc_id, chunk_index=0, score=0.9)
        chunk_b = make_retrieved_chunk("chunk b", doc_id, chunk_index=1, score=8.0)

        results = rrf.fuse([make_retrieved_chunk("test", doc_id, score=0.9)], [])

        assert len(results) == 1
        assert results[0].dense_rank == 1
        assert results[0].lexical_rank is None


class TestRRFDenseRetrieval:
    """Tests for dense retrieval specific RRF scenarios."""

    def test_manual_calculation(self, _set_env):
        """Verify RRF formula against manual calculation."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()
        dense_results = [
            make_retrieved_chunk("a", uuid4(), score=0.9),  # rank 1
            make_retrieved_chunk("b", uuid4(), score=0.8),  # rank 2
        ]
        lexical_results = [
            make_retrieved_chunk("c", uuid4(), score=10.0),  # rank 1
            make_retrieved_chunk("d", uuid4(), score=9.0),   # rank 2
        ]

        results = rrf.fuse(dense_results, lexical_results)

        # Dense rank 1: 1/61
        # Dense rank 2: 1/62
        # Lexical rank 1: 1/61
        # Lexical rank 2: 1/62

        expected_scores = {
            results[0].chunk.chunk_id: 1/61,
            results[1].chunk.chunk_id: 1/61,
            results[2].chunk.chunk_id: 1/62,
            results[3].chunk.chunk_id: 1/62,
        }

        for result in results:
            assert abs(result.rrf_score - expected_scores[result.chunk.chunk_id]) < 1e-10

    def test_rank_ordering(self, _set_env):
        """Results should be ordered by RRF score descending."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()
        dense_results = [
            make_retrieved_chunk("chunk 1", doc_id, score=0.9),  # rank 1 -> 1/61
            make_retrieved_chunk("chunk 2", doc_id, score=0.8),  # rank 2 -> 1/62
        ]
        lexical_results = [
            make_retrieved_chunk("chunk 3", doc_id, score=10.0),  # rank 1 -> 1/61
        ]

        results = rrf.fuse(dense_results, lexical_results)

        # Two chunks have 1/61 (dense rank 1, lexical rank 1)
        # One chunk has 1/62 (dense rank 2)
        assert results[0].rrf_score == 1/61
        assert results[1].rrf_score == 1/61
        assert results[2].rrf_score == 1/62


class TestRRFEdgeCases:
    """Edge case tests for RRF."""

    def test_fuse_multiple_generalized(self, _set_env):
        """fuse_multiple should work with N sources."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        chunk_a_id = uuid4()
        chunk_a = make_retrieved_chunk("a", chunk_id=chunk_a_id)

        results = rrf.fuse_multiple([
            [chunk_a],  # source 1
            [make_retrieved_chunk("a", chunk_id=chunk_a_id)],  # source 2 - same chunk_id!
        ], source_names=["src1", "src2"])

        assert len(results) == 1
        # Same chunk in both -> 1/61 + 1/61 = 2/61
        assert abs(results[0].rrf_score - 2/61) < 1e-10

    def test_fuse_multiple_different_sources(self, _set_env):
        """fuse_multiple with different chunks per source."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        chunk_a = make_retrieved_chunk("chunk a", chunk_id=uuid4())
        chunk_b = make_retrieved_chunk("chunk b", chunk_id=uuid4())

        results = rrf.fuse_multiple([
            [chunk_a],  # source 1
            [chunk_b],  # source 2
        ], source_names=["src1", "src2"])

        assert len(results) == 2
        # Both have 1/61
        for result in results:
            assert abs(result.rrf_score - 1/61) < 1e-10

    def test_fuse_multiple_source_names_mismatch(self, _set_env):
        """fuse_multiple should reject mismatched source_names."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        with pytest.raises(ValueError, match="source_names length must match"):
            rrf.fuse_multiple(
                [[], []],
                source_names=["only_one"]
            )

    def test_fuse_multiple_empty(self, _set_env):
        """fuse_multiple with empty lists should return empty."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        results = rrf.fuse_multiple([])
        assert results == []


class TestRRFIntegration:
    """Integration tests with actual retriever results."""

    def test_rrf_with_retievedchunk_objects(self, _set_env):
        """RRF should work with actual RetrievedChunk objects from retrievers."""
        reset_settings()
        rrf = create_rrf(settings=Settings(rrf_constant=60))

        doc_id = uuid4()

        # Simulate actual dense retriever output
        dense_results = [
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id=uuid4(),
                    document_id=doc_id,
                    chunk_index=0,
                    page_start=1,
                    page_end=1,
                    text="The quick brown fox",
                    approximate_token_count=5,
                ),
                source="dense",
                rank=1,
                score=0.95,
            ),
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id=uuid4(),
                    document_id=doc_id,
                    chunk_index=1,
                    page_start=1,
                    page_end=2,
                    text="jumps over the lazy dog",
                    approximate_token_count=6,
                ),
                source="dense",
                rank=2,
                score=0.85,
            ),
        ]

        # Simulate actual lexical retriever output
        lexical_results = [
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id=dense_results[1].chunk.chunk_id,  # Same chunk!
                    document_id=doc_id,
                    chunk_index=1,
                    page_start=1,
                    page_end=2,
                    text="jumps over the lazy dog",
                    approximate_token_count=6,
                ),
                source="lexical",
                rank=1,
                score=8.5,
            ),
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id=uuid4(),
                    document_id=doc_id,
                    chunk_index=2,
                    page_start=2,
                    page_end=2,
                    text="The fox is quick",
                    approximate_token_count=5,
                ),
                source="lexical",
                rank=2,
                score=7.2,
            ),
        ]

        results = rrf.fuse(dense_results, lexical_results)

        assert len(results) == 3

        # The chunk appearing in both should be rank 1 with highest score
        combined_chunk = None
        for r in results:
            if r.chunk.chunk_id == dense_results[1].chunk.chunk_id:
                combined_chunk = r
                break

        assert combined_chunk is not None
        assert combined_chunk.final_rank == 1
        assert combined_chunk.dense_rank == 2
        assert combined_chunk.lexical_rank == 1
        assert combined_chunk.rrf_score > 1/61  # 1/62 + 1/61 > 1/61


# Import fix for DocumentChunk
from app.core.models import DocumentChunk


class TestRRFFactory:
    """Tests for create_rrf factory function."""

    def test_create_rrf_with_settings(self, _set_env):
        """create_rrf should use settings for k."""
        reset_settings()
        settings = Settings(rrf_constant=75)
        rrf = create_rrf(settings=settings)
        assert rrf.k == 75

    def test_create_rrf_explicit_k_overrides(self, _set_env):
        """Explicit k should override settings."""
        reset_settings()
        rrf = create_rrf(k=100, settings=Settings(rrf_constant=60))
        assert rrf.k == 100

    def test_create_rrf_no_args_uses_default(self, _set_env):
        """create_rrf with no args should use defaults."""
        reset_settings()
        rrf = create_rrf()
        assert rrf.k == 60


if __name__ == "__main__":
    pytest.main([__file__, "-v"])