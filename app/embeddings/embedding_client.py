"""Gemini embedding client implementation.

Uses Google's official ``google-generativeai`` SDK to communicate with the
Gemini Embedding API.  Encapsulates all provider-specific API communication.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import uuid4

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingProviderError
from app.core.interfaces import EmbeddingProvider

logger = logging.getLogger(__name__)


class _GeminiEmbeddingClient(EmbeddingProvider):
    """Gemini embedding provider using the official Google SDK."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._configured = False
        self._model_name = self._settings.embedding_model_name
        self._dimensions = self._settings.embedding_dimensions
        self._document_task_type = self._settings.embedding_task_type
        self._query_task_type = self._settings.embedding_query_task_type

    def _ensure_configured(self) -> None:
        """Initialize the Gemini client with the API key."""
        if self._configured:
            return

        api_key = self._settings.gemini_api_key
        if not api_key:
            raise EmbeddingProviderError(
                "Gemini API key is not configured", cause=ValueError("missing GEMINI_API_KEY")
            )

        genai.configure(api_key=api_key)
        self._configured = True

    def _embed_with_task_type(
        self, texts: list[str], task_type: str
    ) -> list[list[float]]:
        """Embed a batch of texts with the specified task type."""
        self._ensure_configured()

        if not texts:
            raise EmbeddingProviderError(
                "Cannot embed empty text list", cause=ValueError("empty input")
            )

        # Normalize: strip whitespace but preserve internal structure
        normalized = [t.strip() for t in texts if t.strip()]
        if not normalized:
            raise EmbeddingProviderError(
                "All provided texts are empty or whitespace",
                cause=ValueError("empty input after normalization"),
            )

        try:
            # Use the embed_content API with batch support
            response = genai.embed_content(
                model=self._model_name,
                content=normalized,
                task_type=task_type,
                output_dimensionality=self._dimensions,
            )
        except google_exceptions.GoogleAPICallError as exc:
            raise EmbeddingProviderError(
                f"Gemini embedding API call failed: {exc}", cause=exc
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingProviderError(
                f"Unexpected error during embedding: {exc}", cause=exc
            ) from exc

        # Extract embeddings from response
        embeddings = response.get("embedding", [])
        if not embeddings:
            raise EmbeddingProviderError(
                "API returned no embeddings", cause=ValueError("empty embedding response")
            )

        # Validate embedding dimensions
        expected_dim = self._dimensions
        for i, emb in enumerate(embeddings):
            if not isinstance(emb, list):
                raise EmbeddingProviderError(
                    f"Embedding {i} is not a list of floats",
                    cause=TypeError(f"invalid embedding type: {type(emb)}"),
                )
            if len(emb) != expected_dim:
                raise EmbeddingProviderError(
                    f"Embedding {i} has dimension {len(emb)} but {expected_dim} was expected",
                    cause=ValueError("dimension mismatch"),
                )
            # Validate numerical values
            for j, val in enumerate(emb):
                if not isinstance(val, (int, float)):
                    raise EmbeddingProviderError(
                        f"Embedding {i}[{j}] is not numeric: {type(val)}",
                        cause=TypeError("non-numeric embedding value"),
                    )
                if val != val or val == float("inf") or val == float("-inf"):  # noqa: PLR0124
                    raise EmbeddingProviderError(
                        f"Embedding {i}[{j}] is NaN or infinite",
                        cause=ValueError("invalid numeric value in embedding"),
                    )

        return embeddings

    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text (document chunk)."""
        embeddings = self._embed_with_task_type([text], self._document_task_type)
        return embeddings[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts (document chunks)."""
        return self._embed_with_task_type(texts, self._document_task_type)

    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a search query."""
        embeddings = self._embed_with_task_type([query], self._query_task_type)
        return embeddings[0]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of search queries."""
        return self._embed_with_task_type(queries, self._query_task_type)


def create_embedding_client(settings: Settings | None = None) -> EmbeddingProvider:
    """Factory that returns a :class:`EmbeddingProvider` implementation."""
    return _GeminiEmbeddingClient(settings=settings)