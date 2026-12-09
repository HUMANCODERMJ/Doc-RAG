"""Reciprocal Rank Fusion (RRF) implementation.

Provides a standalone, independently testable RRF implementation for
fusing ranked results from multiple retrieval systems.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.models import (
    DocumentChunk,
    HybridChunkResult,
    HybridSearchResult,
    RetrievedChunk,
)


@dataclass
class RRFContribution:
    """Contribution of a single retrieval system to a chunk's RRF score."""

    rank: int  # One-based rank in that system's results
    score: float | None  # Original retrieval score from that system
    contribution: float = 0.0  # 1 / (k + rank)

    def __post_init__(self):
        if self.rank < 1:
            raise ValueError("rank must be >= 1")


@dataclass
class RRFChunkInfo:
    """Aggregated information about a chunk across all retrieval systems."""

    chunk: DocumentChunk
    dense: RRFContribution | None = None
    lexical: RRFContribution | None = None

    @property
    def rrf_score(self) -> float:
        """Total RRF score: sum of contributions from all systems."""
        total = 0.0
        if self.dense:
            total += self.dense.contribution
        if self.lexical:
            total += self.lexical.contribution
        return total

    @property
    def has_dense(self) -> bool:
        return self.dense is not None

    @property
    def has_lexical(self) -> bool:
        return self.lexical is not None

    @property
    def dense_rank(self) -> int | None:
        return self.dense.rank if self.dense else None

    @property
    def lexical_rank(self) -> int | None:
        return self.lexical.rank if self.lexical else None

    @property
    def dense_score(self) -> float | None:
        return self.dense.score if self.dense else None

    @property
    def lexical_score(self) -> float | None:
        return self.lexical.score if self.lexical else None


class ReciprocalRankFusion:
    """Reciprocal Rank Fusion for combining multiple ranked result lists.

    Implements the standard RRF formula:
        RRF(d) = Σ [1 / (k + rank(d))]

    Where:
    - d = document/chunk
    - k = RRF smoothing constant (default 60)
    - rank(d) = one-based position in a retrieval result list
    - Sum includes each retrieval system in which the chunk appears

    The implementation:
    - Uses one-based ranks
    - Deduplicates using stable chunk IDs
    - Sums contributions when the same chunk appears in multiple lists
    - Does not compare raw BM25 scores with dense similarity scores
    - Does not normalize raw scores before fusion
    - Preserves each retriever's original rank
    - Supports chunks found by only one retrieval system
    - Handles empty retrieval lists
    - Handles duplicate entries safely
    - Uses deterministic tie-breaking (chunk_id for final ordering)
    """

    def __init__(self, k: int = 60) -> None:
        """Initialize RRF with smoothing constant k.

        Args:
            k: RRF smoothing constant. Must be >= 1.

        Raises:
            ValueError: If k < 1.
        """
        if k < 1:
            raise ValueError("RRF constant k must be >= 1")
        self._k = k

    @property
    def k(self) -> int:
        return self._k

    def fuse(
        self,
        dense_results: list[RetrievedChunk],
        lexical_results: list[RetrievedChunk],
    ) -> list[HybridChunkResult]:
        """Fuse two ranked result lists using RRF.

        Args:
            dense_results: Ranked results from dense retrieval (best first).
            lexical_results: Ranked results from lexical retrieval (best first).

        Returns:
            List of HybridChunkResult objects ranked by RRF score (best first),
            with deterministic tie-breaking by chunk_id.
        """
        # Aggregate contributions per chunk_id
        chunk_info: dict[UUID, RRFChunkInfo] = {}

        # Process dense results
        for rank, rc in enumerate(dense_results, start=1):
            chunk_id = rc.chunk.chunk_id
            if chunk_id not in chunk_info:
                chunk_info[chunk_id] = RRFChunkInfo(chunk=rc.chunk)
            chunk_info[chunk_id].dense = RRFContribution(
                rank=rank,
                score=rc.score,
                contribution=1.0 / (self._k + rank),
            )

        # Process lexical results
        for rank, rc in enumerate(lexical_results, start=1):
            chunk_id = rc.chunk.chunk_id
            if chunk_id not in chunk_info:
                chunk_info[chunk_id] = RRFChunkInfo(chunk=rc.chunk)
            chunk_info[chunk_id].lexical = RRFContribution(
                rank=rank,
                score=rc.score,
                contribution=1.0 / (self._k + rank),
            )

        # Convert to HybridChunkResult list
        hybrid_results: list[HybridChunkResult] = []
        for chunk_id, info in chunk_info.items():
            hybrid_results.append(
                HybridChunkResult(
                    chunk=info.chunk,
                    dense_rank=info.dense_rank,
                    lexical_rank=info.lexical_rank,
                    dense_score=info.dense_score,
                    lexical_score=info.lexical_score,
                    rrf_dense_contribution=info.dense.contribution if info.dense else 0.0,
                    rrf_lexical_contribution=info.lexical.contribution if info.lexical else 0.0,
                    rrf_score=info.rrf_score,
                    final_rank=1,  # Placeholder, will be set after sorting
                )
            )

        # Sort by RRF score descending, then by chunk_id for deterministic tie-breaking
        hybrid_results.sort(key=lambda x: (-x.rrf_score, x.chunk.chunk_id))

        # Assign final ranks
        for rank, result in enumerate(hybrid_results, start=1):
            result.final_rank = rank

        return hybrid_results

    def fuse_multiple(
        self,
        result_lists: list[list[RetrievedChunk]],
        source_names: list[str] | None = None,
    ) -> list[HybridChunkResult]:
        """Fuse multiple ranked result lists using RRF.

        Generalized version supporting N retrieval systems.

        Args:
            result_lists: List of ranked result lists (best first).
            source_names: Optional names for each source (used for debugging/metadata).

        Returns:
            List of HybridChunkResult objects ranked by RRF score.
        """
        if not result_lists:
            return []

        num_sources = len(result_lists)
        if source_names is None:
            source_names = [f"source_{i}" for i in range(num_sources)]
        elif len(source_names) != num_sources:
            raise ValueError("source_names length must match result_lists length")

        # Aggregate contributions per chunk_id
        # Structure: chunk_id -> source_name -> RRFContribution
        chunk_info: dict[UUID, dict[str, RRFContribution]] = defaultdict(dict)

        for source_idx, (results, source_name) in enumerate(zip(result_lists, source_names)):
            for rank, rc in enumerate(results, start=1):
                chunk_id = rc.chunk.chunk_id
                if source_name not in chunk_info[chunk_id]:
                    chunk_info[chunk_id][source_name] = RRFContribution(
                        rank=rank,
                        score=rc.score,
                        contribution=1.0 / (self._k + rank),
                    )

        # Convert to HybridChunkResult list
        hybrid_results: list[HybridChunkResult] = []
        for chunk_id, sources in chunk_info.items():
            # Find the chunk object
            chunk = None
            for results in result_lists:
                for rc in results:
                    if rc.chunk.chunk_id == chunk_id:
                        chunk = rc.chunk
                        break
                if chunk:
                    break

            if chunk is None:
                continue

            # Calculate total RRF score
            total_rrf = sum(c.contribution for c in sources.values())

            # Extract dense and lexical if present (for backward compatibility)
            dense_contrib = sources.get("dense") or sources.get("dense_retrieval")
            lexical_contrib = sources.get("lexical") or sources.get("lexical_search")

            # Ensure at least one source has a rank
            if not any(c.rank for c in sources.values()):
                raise ValueError("chunk must have at least a dense_rank or lexical_rank")

            hybrid_results.append(
                HybridChunkResult(
                    chunk=chunk,
                    dense_rank=dense_contrib.rank if dense_contrib else (list(sources.values())[0].rank if sources else None),
                    lexical_rank=lexical_contrib.rank if lexical_contrib else (list(sources.values())[1].rank if len(sources) > 1 else None),
                    dense_score=dense_contrib.score if dense_contrib else None,
                    lexical_score=lexical_contrib.score if lexical_contrib else None,
                    rrf_dense_contribution=dense_contrib.contribution if dense_contrib else 0.0,
                    rrf_lexical_contribution=lexical_contrib.contribution if lexical_contrib else 0.0,
                    rrf_score=total_rrf,
                    final_rank=1,  # Placeholder, will be set after sorting
                )
            )

        # Sort by RRF score descending, then by chunk_id for deterministic tie-breaking
        hybrid_results.sort(key=lambda x: (-x.rrf_score, x.chunk.chunk_id))

        # Assign final ranks
        for rank, result in enumerate(hybrid_results, start=1):
            result.final_rank = rank

        return hybrid_results


def create_rrf(k: int | None = None, settings: Settings | None = None) -> ReciprocalRankFusion:
    """Factory that creates an RRF instance with configuration.

    Args:
        k: RRF constant k. If None, uses settings.rrf_constant.
        settings: Optional Settings object for default k.

    Returns:
        Configured ReciprocalRankFusion instance.
    """
    if k is None:
        settings = settings or get_settings()
        k = settings.rrf_constant
    return ReciprocalRankFusion(k=k)