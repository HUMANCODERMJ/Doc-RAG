"""Unit tests for centralized application configuration."""

import os
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsError

from app.core.config import Settings, get_settings, reset_settings


@pytest.fixture(autouse=True)
def _clean_settings() -> None:
    """Ensure settings cache is reset between tests."""
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def _set_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a minimal valid environment for Settings."""
    env: dict[str, str] = {
        "GEMINI_API_KEY": "test-api-key-12345",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_settings_loads_from_environment(_set_env: None) -> None:
    """Settings should load required and optional values from environment."""
    settings = Settings()
    assert settings.gemini_api_key == "test-api-key-12345"
    assert settings.gemini_model_name == "gemini-1.5-pro"
    assert settings.chunk_size == 800


def test_settings_defaults(_set_env: None) -> None:
    """Non-secret settings should have sensible defaults."""
    settings = Settings()
    assert settings.embedding_dimensions == 768
    assert settings.chroma_persist_directory == "data/chroma"
    assert settings.chroma_collection_name == "document_embeddings"
    assert settings.final_top_k == 5
    assert settings.context_token_budget == 4000
    assert settings.temperature == 0.3


def test_settings_missing_required_key_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings should fail validation when GEMINI_API_KEY is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # Ignore .env as well so a developer's local API key cannot affect the test.
    with pytest.raises((ValidationError, SettingsError, ValueError)):
        Settings(_env_file=None)


def test_chunk_overlap_must_be_less_than_chunk_size(
    _set_env: None,
) -> None:
    """chunk_overlap >= chunk_size should be rejected by validation."""
    with pytest.raises(ValidationError):
        Settings(gemini_api_key="k", chunk_size=500, chunk_overlap=500)


def test_final_top_k_must_not_exceed_candidates(_set_env: None) -> None:
    """final_top_k above max(dense_retrieval_top_k, lexical_retrieval_top_k) should be rejected."""
    with pytest.raises(ValidationError):
        Settings(
            gemini_api_key="k",
            dense_retrieval_top_k=3,
            lexical_retrieval_top_k=3,
            final_top_k=10,
        )


def test_invalid_temperature_rejected(_set_env: None) -> None:
    """Temperature outside [0, 2] should be rejected."""
    with pytest.raises(ValidationError):
        Settings(gemini_api_key="k", temperature=3.0)


def test_get_settings_caches_instance(_set_env: None) -> None:
    """get_settings should return the same instance across calls."""
    first = get_settings()
    second = get_settings()
    assert first is second


def test_reset_settings_clears_cache(_set_env: None) -> None:
    """reset_settings should force re-initialization on next get_settings call."""
    get_settings()
    reset_settings()
    # New instance after reset (same values since env unchanged)
    second = get_settings()
    assert second.gemini_api_key == "test-api-key-12345"


def test_extra_fields_ignored(_set_env: None) -> None:
    """Unknown environment fields should be ignored (extra='ignore')."""
    settings = Settings(gemini_api_key="k", unknown_field="ignored")
    assert not hasattr(settings, "unknown_field")
