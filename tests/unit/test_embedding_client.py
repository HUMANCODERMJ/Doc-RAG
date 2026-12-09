"""Unit tests for Gemini embedding client (Milestone 3)."""

import os
from unittest.mock import MagicMock, patch

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import EmbeddingProviderError
from app.embeddings.embedding_client import create_embedding_client


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


def test_embedding_client_creation(_set_env):
    """Embedding client should be created with valid settings."""
    reset_settings()
    client = create_embedding_client(Settings(embedding_batch_size=32))
    assert client is not None


def test_embed_text_returns_vector(_set_env):
    """embed_text should return a list of floats."""
    reset_settings()
    client = create_embedding_client()

    # Mock the genai.embed_content call
    with patch("google.generativeai.embed_content") as mock_embed:
        mock_embed.return_value = {
            "embedding": [[0.1] * 768]
        }

        embedding = client.embed_text("test text")

        assert isinstance(embedding, list)
        assert len(embedding) == 768
        assert all(isinstance(x, (int, float)) for x in embedding)
        mock_embed.assert_called_once()


def test_embed_batch_preserves_order(_set_env):
    """embed_batch should return embeddings in the same order as input."""
    reset_settings()
    client = create_embedding_client()

    with patch("google.generativeai.embed_content") as mock_embed:
        mock_embed.return_value = {
            "embedding": [[0.1] * 768, [0.2] * 768, [0.3] * 768]
        }

        texts = ["first text", "second text", "third text"]
        embeddings = client.embed_batch(texts)

        assert len(embeddings) == 3
        assert embeddings[0] == [0.1] * 768
        assert embeddings[1] == [0.2] * 768
        assert embeddings[2] == [0.3] * 768


def test_embed_text_empty_input_raises(_set_env):
    """embed_text with empty string should raise EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client()

    with pytest.raises(EmbeddingProviderError):
        client.embed_text("")


def test_embed_batch_empty_list_raises(_set_env):
    """embed_batch with empty list should raise EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client()

    with pytest.raises(EmbeddingProviderError):
        client.embed_batch([])


def test_embed_batch_all_whitespace_raises(_set_env):
    """embed_batch with all whitespace should raise EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client()

    with pytest.raises(EmbeddingProviderError):
        client.embed_batch(["   ", "\n\t"])


def test_api_error_wrapped_in_embedding_provider_error(_set_env):
    """Google API errors should be wrapped in EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client()

    with patch("google.generativeai.embed_content") as mock_embed:
        from google.api_core import exceptions as google_exceptions
        mock_embed.side_effect = google_exceptions.GoogleAPICallError("API failed")

        with pytest.raises(EmbeddingProviderError) as exc_info:
            client.embed_text("test")

        assert "API failed" in str(exc_info.value)


def test_invalid_dimension_raises(_set_env):
    """Mismatched embedding dimension should raise EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client(Settings(embedding_dimensions=768))

    with patch("google.generativeai.embed_content") as mock_embed:
        # Return wrong dimension
        mock_embed.return_value = {"embedding": [[0.1] * 512]}

        with pytest.raises(EmbeddingProviderError) as exc_info:
            client.embed_text("test")

        assert "dimension" in str(exc_info.value).lower()


def test_nan_in_embedding_raises(_set_env):
    """NaN in embedding should raise EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client()

    with patch("google.generativeai.embed_content") as mock_embed:
        mock_embed.return_value = {"embedding": [[float("nan")] * 768]}

        with pytest.raises(EmbeddingProviderError) as exc_info:
            client.embed_text("test")

        assert "nan" in str(exc_info.value).lower()


def test_infinite_in_embedding_raises(_set_env):
    """Infinite value in embedding should raise EmbeddingProviderError."""
    reset_settings()
    client = create_embedding_client()

    with patch("google.generativeai.embed_content") as mock_embed:
        mock_embed.return_value = {"embedding": [[float("inf")] * 768]}

        with pytest.raises(EmbeddingProviderError) as exc_info:
            client.embed_text("test")

        assert "infinite" in str(exc_info.value).lower()


def test_embed_query_uses_query_task_type(_set_env):
    """embed_query should use the query task type."""
    reset_settings()
    client = create_embedding_client()

    with patch("google.generativeai.embed_content") as mock_embed:
        mock_embed.return_value = {"embedding": [[0.1] * 768]}

        client.embed_query("test query")

        # Check task_type was passed
        call_kwargs = mock_embed.call_args.kwargs
        assert call_kwargs["task_type"] == "RETRIEVAL_QUERY"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch):
    """Missing/invalid API key should raise EmbeddingProviderError."""
    # Remove any API key from environment
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    reset_settings()
    # Provide a dummy key to Settings (pydantic requires it), but client will fail on actual API call
    settings = Settings(gemini_api_key="dummy-invalid-key", embedding_dimensions=768)
    client = create_embedding_client(settings)

    with pytest.raises(EmbeddingProviderError) as exc_info:
        client.embed_text("test")

    assert "api key" in str(exc_info.value).lower() or "authentication" in str(exc_info.value).lower()