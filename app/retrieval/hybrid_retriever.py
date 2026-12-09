"""Hybrid retriever implementation.

Combines dense and lexical retrieval using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import RetrievalError
from app.core.interfaces import LexicalSearchProvider, VectorStore
from app.core.models import DocumentChunk, RetrievedChunk
from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.lexical_retriever import LexicalRetriever
from app.retrieval.rrf import ReciprocalRankFusion, create_rrf
from app.core.models import HybridSearchResult


logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid retrieval combining dense and lexical search with RRF."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        lexical_retriever: LexicalRetriever,
        rrf: ReciprocalRankFusion,
        settings: Settings | None = None,
    ) -> None:
        self._dense_retriever = dense_retriever
        self._lexical_retriever = lexical_retriever
        self._rrf = rrf
        self._settings = settings or get_settings()
        self._final_top_k = self._settings.final_top_k
        self._dense_top_k = self._settings.dense_retrieval_top_k
        self._lexical_top_k = self._settings.lexical_retrieval_top_k

    def retrieve(
        self,
        query: str,
        document_id: str | UUID | None = None,
        dense_top_k: int | None = None,
        lexical_top_k: int | None = None,
        final_top_k: int | None = None,
    ) -> list:  # list[HybridChunkResult] but avoiding circular import
        """Retrieve relevant chunks using hybrid dense + lexical search with RRF.

        Args:
            query: The search query text.
            document_id: Optional document ID to scope the search.
            dense_top_k: Number of dense results to retrieve (overrides config).
            lexical_top_k: Number of lexical results to retrieve (overrides config).
            final_top_k: Number of final fused results (overrides config).

        Returns:
            List of hybrid chunk results ranked by RRF score (best first).

        Raises:
            RetrievalError: If retrieval fails (strict failure mode - any
                retrieval source failure raises an exception).
        """
        try:
            if not query.strip():
                return []

            k_dense = dense_top_k or self._dense_top_k
            k_lexical = lexical_top_k or self._lexical_top_k
            k_final = final_top_k or self._final_top_k

            logger.debug(
                "Hybrid retrieval: query='%s...', dense_k=%d, lexical_k=%d, final_k=%d",
                query[:100], k_dense, k_lexical, k_final
            )

            # Step 1: Dense retrieval
            dense_results = self._dense_retriever.retrieve(
                query=query,
                document_id=document_id,
                top_k=k_dense,
            )

            # Step 2: Lexical retrieval
            lexical_results = self._lexical_retriever.retrieve(
                query=query,
                document_id=document_id,
                top_k=k_lexical,
            )

            logger.debug(
                "Dense: %d results, Lexical: %d results",
                len(dense_results), len(lexical_results)
            )

            # Step 3: RRF fusion
            # Import here to avoid circular import
            from app.retrieval.rrf import ReciprocalRankFusion
            from app.core.models import HybridChunkResult

            hybrid_results = self._rrf.fuse(dense_results, lexical_results)

            # Trim to final top-K
            final_results = hybrid_results[:k_final]

            logger.debug(
                "Hybrid retrieval for '%s': %d final results",
                query[:100], len(final_results)
            )

            return final_results

        except RetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(
                f"Hybrid retrieval failed for query '{query[:100]}': {exc}", cause=exc
            ) from exc


def create_hybrid_retriever(
    dense_retriever: DenseRetriever | None = None,
    lexical_retriever: LexicalRetriever | None = None,
    rrf: ReciprocalRankFusion | None = None,
    settings: Settings | None = None,
) -> HybridRetriever:
    """Factory that builds a :class:`HybridRetriever` with default
    implementations when none are supplied."""
    if dense_retriever is None:
        from app.retrieval.dense_retriever import create_dense_retriever
        dense_retriever = create_dense_retriever(settings=settings)
    if lexical_retriever is None:
        from app.retrieval.lexical_retriever import create_lexical_retriever
        lexical_retriever = create_lexical_retriever(settings=settings)
    if rrf is None:
        from app.retrieval.rrf import create_rrf
        rrf = create_rrf(settings=settings)

    return HybridRetriever(
        dense_retriever=dense_retriever,
        lexical_retriever=lexical_retriever,
        rrf=rrf,
        settings=settings,
    )