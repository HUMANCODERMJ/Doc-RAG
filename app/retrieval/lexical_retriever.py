"""Lexical retriever implementation.

Performs BM25-based keyword search using the BM25 index.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import RetrievalError
from app.core.interfaces import LexicalSearchProvider
from app.core.models import DocumentChunk, RetrievedChunk
from app.retrieval.bm25_index import BM25Index, create_bm25_index


logger = logging.getLogger(__name__)


class LexicalRetriever(LexicalSearchProvider):
    """Lexical retrieval using BM25 index.

    Implements LexicalSearchProvider for test compatibility.
    """

    def __init__(
        self,
        bm25_index: BM25Index,
        settings: Settings | None = None,
    ) -> None:
        self._bm25_index = bm25_index
        self._settings = settings or get_settings()
        self._top_k = self._settings.bm25_top_k

    # ---- LexicalSearchProvider interface implementation ----

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Add chunks to the BM25 index."""
        self._bm25_index.add_chunks(chunks)

    def search(self, query: str, top_k: int) -> list[tuple[DocumentChunk, float]]:
        """Search the BM25 index and return raw (chunk, score) tuples.

        This is the raw LexicalSearchProvider interface; returns
        (DocumentChunk, float) pairs for the given query.
        """
        if not query.strip():
            return []
        return self._bm25_index.search(query=query, top_k=top_k)

    def remove_document(self, document_id: str) -> None:
        """Remove all chunks for a document from the BM25 index."""
        self._bm25_index.remove_document(document_id)

    # ---- Higher-level retrieve method ----

    def retrieve(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for a query using BM25 lexical search.

        Args:
            query: The search query text.
            document_id: Optional document ID to scope the search.
            top_k: Number of results to return (overrides config default).

        Returns:
            List of RetrievedChunk objects ranked by BM25 score (best first).

        Raises:
            RetrievalError: If retrieval fails.
        """
        try:
            if not query.strip():
                return []

            k = top_k or self._top_k

            # Search BM25 index
            doc_id_str = document_id
            results = self._bm25_index.search(
                query=query,
                top_k=k,
                document_id=doc_id_str,
            )

            # Convert to RetrievedChunk objects
            retrieved: list[RetrievedChunk] = []
            for rank, (chunk, score) in enumerate(results, start=1):
                # BM25 scores are not normalized to [0, 1]; they can be any positive value
                # We pass the raw score through; upstream fusion handles normalization
                retrieved.append(
                    RetrievedChunk(
                        chunk=chunk,
                        source="lexical",
                        rank=rank,
                        score=score,
                    )
                )

            logger.debug("Lexical retrieval for '%s': %d results", query[:100], len(retrieved))
            return retrieved

        except RetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(
                f"Lexical retrieval failed for query '{query[:100]}': {exc}", cause=exc
            ) from exc


def create_lexical_retriever(
    bm25_index: BM25Index | None = None,
    settings: Settings | None = None,
) -> LexicalRetriever:
    """Factory that builds a :class:`LexicalRetriever` with default
    implementation when none is supplied."""
    if bm25_index is None:
        from app.retrieval.bm25_index import create_bm25_index

        bm25_index = create_bm25_index(settings=settings)

    return LexicalRetriever(
        bm25_index=bm25_index,
        settings=settings,
    )