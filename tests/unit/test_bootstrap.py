"""Unit tests for application bootstrap and dependency wiring."""

import os

import pytest

from app.bootstrap import BootstrapResult, bootstrap
from app.core.config import reset_settings
from app.core.exceptions import AppError
from app.core.interfaces import (
    ChunkRepository,
    DocumentRepository,
    EmbeddingProvider,
    LLMProvider,
    LexicalSearchProvider,
    PDFExtractor,
    TextChunker,
    TextCleaner,
    VectorStore,
)


@pytest.fixture(autouse=True)
def _set_test_env() -> None:
    """Provide a minimal valid environment for Settings used by bootstrap."""
    os.environ["GEMINI_API_KEY"] = "test-bootstrap-key"
    yield
    os.environ.pop("GEMINI_API_KEY", None)


def test_bootstrap_returns_bootstrap_result() -> None:
    """bootstrap() should return a fully populated BootstrapResult."""
    reset_settings()
    result = bootstrap()
    assert isinstance(result, BootstrapResult)
    assert result.settings is not None


def test_bootstrap_implements_all_protocols() -> None:
    """Every dependency in BootstrapResult should satisfy its Protocol interface."""
    result = bootstrap()
    assert isinstance(result.pdf_extractor, PDFExtractor)
    assert isinstance(result.text_cleaner, TextCleaner)
    assert isinstance(result.text_chunker, TextChunker)
    assert isinstance(result.embedding_provider, EmbeddingProvider)
    assert isinstance(result.vector_store, VectorStore)
    assert isinstance(result.document_repository, DocumentRepository)
    assert isinstance(result.chunk_repository, ChunkRepository)
    assert isinstance(result.lexical_search, LexicalSearchProvider)
    assert isinstance(result.llm_provider, LLMProvider)


def test_placeholder_components_raise_not_implemented() -> None:
    """Placeholder components should raise NotImplementedError on any access."""
    result = bootstrap()

    with pytest.raises(NotImplementedError):
        result.pdf_extractor.extract("dummy.pdf")

    with pytest.raises(NotImplementedError):
        result.text_cleaner.clean("text")

    with pytest.raises(NotImplementedError):
        result.text_chunker.chunk("doc-id", [])

    with pytest.raises(NotImplementedError):
        result.embedding_provider.embed_text("text")

    with pytest.raises(NotImplementedError):
        result.vector_store.add_chunks("doc-id", [], [])

    with pytest.raises(NotImplementedError):
        result.vector_store.search([0.1, 0.2], 5)

    with pytest.raises(NotImplementedError):
        result.document_repository.save(None)

    with pytest.raises(NotImplementedError):
        result.document_repository.get("doc-id")

    with pytest.raises(NotImplementedError):
        result.chunk_repository.save([])

    with pytest.raises(NotImplementedError):
        result.lexical_search.search("query", 5)

    with pytest.raises(NotImplementedError):
        result.llm_provider.generate_answer("question", [])


def test_bootstrap_messages_are_descriptive() -> None:
    """NotImplementedError messages should name the component."""
    result = bootstrap()
    try:
        result.pdf_extractor.extract("dummy.pdf")
    except NotImplementedError as exc:
        assert "PDFExtractor" in str(exc)
