"""Dense vector retriever implementation.

Performs dense similarity search using the embedding service and vector store.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import RetrievalError
from app.core.interfaces import EmbeddingProvider, VectorStore
from app.core.models import DocumentChunk, RetrievedChunk
from app.embeddings.embedding_service import EmbeddingService


logger = logging.getLogger(__name__)


class DenseRetriever:
    """Dense vector retrieval using embeddings and a vector store."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        settings: Settings | None = None,
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._settings = settings or get_settings()
        self._top_k = self._settings.dense_top_k

    def retrieve(
        self, query: str, document_id: str | UUID | None = None, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for a query using dense vector similarity.

        Args:
            query: The search query text.
            document_id: Optional document ID to scope the search.
            top_k: Number of results to return (overrides config default).

        Returns:
            List of RetrievedChunk objects ranked by similarity (best first).

        Raises:
            RetrievalError: If retrieval fails.
        """
        try:
            k = top_k or self._top_k

            # Generate query embedding
            query_embedding = self._embedding_service.embed_query(query)

            # Search vector store
            doc_id_str = str(document_id) if document_id else None
            results = self._vector_store.search(
                query_embedding=query_embedding,
                top_k=k,
                document_id=doc_id_str,
            )

            # Convert to RetrievedChunk objects
            retrieved: list[RetrievedChunk] = []
            for rank, (chunk, distance) in enumerate(results, start=1):
                # Convert distance to similarity score (for cosine: 1 - distance)
                # ChromaDB cosine distance returns values in [0, 2], where 0 is identical
                # We convert to similarity in [0, 1] where 1 is identical
                if self._settings.chroma_distance_metric == "cosine":
                    # Cosine distance in ChromaDB: 1 - cosine_similarity
                    # So similarity = 1 - distance
                    score = 1.0 - distance
                elif self._settings.chroma_distance_metric == "ip":
                    # Inner product: higher is better, but unbounded
                    # Use negative distance as pseudo-score (ChromaDB returns negative IP as distance)
                    score = -distance
                else:  # l2
                    # L2 distance: lower is better, unbounded
                    # Convert to pseudo-similarity: 1 / (1 + distance)
                    score = 1.0 / (1.0 + distance)

                # Clamp to valid range
                score = max(0.0, min(1.0, score))

                retrieved.append(
                    RetrievedChunk(
                        chunk=chunk,
                        source="dense",
                        rank=rank,
                        score=score,
                    )
                )

            return retrieved

        except RetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(
                f"Dense retrieval failed for query '{query[:100]}': {exc}", cause=exc
            ) from exc


def create_dense_retriever(
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    settings: Settings | None = None,
) -> DenseRetriever:
    """Factory that builds a :class:`DenseRetriever` with default
    implementations when none are supplied."""
    if embedding_service is None:
        from app.embeddings.embedding_service import create_embedding_service

        embedding_service = create_embedding_service(settings=settings)
    if vector_store is None:
        from app.storage.chroma_store import create_chroma_store

        vector_store = create_chroma_store(settings=settings)

    return DenseRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=settings,
    )