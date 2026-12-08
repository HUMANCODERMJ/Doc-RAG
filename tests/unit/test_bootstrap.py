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

    # Ingestion components (PDFExtractor, TextCleaner, TextChunker) have real
    # implementations in Milestone 2; only infrastructure components remain
    # placeholders.
    placeholders = [
        ("embedding_provider", lambda: result.embedding_provider.embed_text("text")),
        ("embedding_provider", lambda: result.embedding_provider.embed_batch(["text"])),
        ("vector_store", lambda: result.vector_store.add_chunks("doc-id", [], [])),
        ("vector_store", lambda: result.vector_store.search([0.1, 0.2], 5)),
        ("vector_store", lambda: result.vector_store.delete_document("doc-id")),
        ("document_repository", lambda: result.document_repository.save(None)),
        ("document_repository", lambda: result.document_repository.get("doc-id")),
        ("document_repository", lambda: result.document_repository.list_all()),
        ("document_repository", lambda: result.document_repository.update_status("doc-id", "INDEXED")),
        ("chunk_repository", lambda: result.chunk_repository.save([])),
        ("chunk_repository", lambda: result.chunk_repository.get_by_document("doc-id")),
        ("chunk_repository", lambda: result.chunk_repository.delete_by_document("doc-id")),
        ("lexical_search", lambda: result.lexical_search.add_chunks([])),
        ("lexical_search", lambda: result.lexical_search.search("query", 5)),
        ("lexical_search", lambda: result.lexical_search.remove_document("doc-id")),
        ("llm_provider", lambda: result.llm_provider.generate_answer("question", [])),
        ("llm_provider", lambda: result.llm_provider.generate_summary("text")),
    ]

    for _name, call in placeholders:
        with pytest.raises(NotImplementedError):
            call()


def test_ingestion_components_are_real_implementations() -> None:
    """Ingestion components should be real implementations, not placeholders."""
    result = bootstrap()

    # A missing file should surface a real error, not NotImplementedError.
    with pytest.raises(FileNotFoundError):
        result.pdf_extractor.extract("dummy.pdf")

    # Real implementations should accept normal input.
    cleaned = result.text_cleaner.clean("Hello   world")
    assert cleaned == "Hello world"



def test_bootstrap_messages_are_descriptive() -> None:
    """NotImplementedError messages should name the component."""
    result = bootstrap()
    try:
        result.embedding_provider.embed_text("text")
    except NotImplementedError as exc:
        assert "EmbeddingProvider" in str(exc)
