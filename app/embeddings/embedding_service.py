"""Embedding service orchestration.

Coordinates batch embedding generation through an injected EmbeddingProvider.
Preserves input ordering, validates outputs, and enforces configuration compliance.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingProviderError
from app.core.interfaces import EmbeddingProvider
from app.core.models import DocumentChunk


logger = logging.getLogger(__name__)


class EmbeddingService:
    """Orchestrates embedding generation for document chunks and queries."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        settings: Settings | None = None,
    ) -> None:
        self._provider = embedding_provider
        self._settings = settings or get_settings()
        self._batch_size = self._settings.embedding_batch_size

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[list[float]]:
        """Generate embeddings for a list of document chunks.

        Args:
            chunks: List of DocumentChunk objects to embed.

        Returns:
            List of embedding vectors in the same order as input chunks.

        Raises:
            EmbeddingProviderError: If the provider fails or returns invalid embeddings.
            ValueError: If input is empty or chunk count doesn't match embedding count.
        """
        if not chunks:
            raise ValueError("Cannot embed empty chunk list")

        texts = [chunk.text for chunk in chunks]
        if not any(texts):
            raise ValueError("All chunks have empty text")

        # Process in batches
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            try:
                batch_embeddings = self._provider.embed_batch(batch)
            except EmbeddingProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise EmbeddingProviderError(
                    f"Batch embedding failed for batch {i // self._batch_size}: {exc}",
                    cause=exc,
                ) from exc

            # Validate batch output
            if len(batch_embeddings) != len(batch):
                raise EmbeddingProviderError(
                    f"Batch {i // self._batch_size}: expected {len(batch)} embeddings, "
                    f"got {len(batch_embeddings)}",
                    cause=ValueError("embedding count mismatch"),
                )

            # Validate dimensions
            expected_dim = self._settings.embedding_dimensions
            for j, emb in enumerate(batch_embeddings):
                if len(emb) != expected_dim:
                    raise EmbeddingProviderError(
                        f"Batch {i // self._batch_size}, item {j}: "
                        f"dimension {len(emb)} != expected {expected_dim}",
                        cause=ValueError("dimension mismatch"),
                    )

            all_embeddings.extend(batch_embeddings)

        if len(all_embeddings) != len(chunks):
            raise EmbeddingProviderError(
                f"Total embedding count {len(all_embeddings)} != chunk count {len(chunks)}",
                cause=ValueError("final embedding count mismatch"),
            )

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single search query.

        Args:
            query: The search query text.

        Returns:
            Embedding vector for the query.

        Raises:
            EmbeddingProviderError: If the provider fails or returns invalid embedding.
            ValueError: If query is empty.
        """
        if not query.strip():
            raise ValueError("Query text must not be empty")

        try:
            # Use the query-specific task type if available
            if hasattr(self._provider, "embed_query"):
                return self._provider.embed_query(query)
            # Fallback to single-text embedding
            return self._provider.embed_text(query)
        except EmbeddingProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingProviderError(
                f"Query embedding failed: {exc}", cause=exc
            ) from exc

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of search queries.

        Args:
            queries: List of search query texts.

        Returns:
            List of embedding vectors in the same order as input queries.

        Raises:
            EmbeddingProviderError: If the provider fails or returns invalid embeddings.
            ValueError: If input is empty or any query is empty.
        """
        if not queries:
            raise ValueError("Cannot embed empty query list")

        for i, q in enumerate(queries):
            if not q.strip():
                raise ValueError(f"Query at index {i} is empty")

        try:
            if hasattr(self._provider, "embed_queries"):
                return self._provider.embed_queries(queries)
            # Fallback: embed one by one
            return [self.embed_query(q) for q in queries]
        except EmbeddingProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingProviderError(
                f"Batch query embedding failed: {exc}", cause=exc
            ) from exc


def create_embedding_service(
    embedding_provider: EmbeddingProvider | None = None,
    settings: Settings | None = None,
) -> EmbeddingService:
    """Factory that builds an :class:`EmbeddingService` with default
    implementations when none are supplied."""
    if embedding_provider is None:
        from app.embeddings.embedding_client import create_embedding_client

        embedding_provider = create_embedding_client(settings=settings)

    return EmbeddingService(
        embedding_provider=embedding_provider,
        settings=settings,
    )