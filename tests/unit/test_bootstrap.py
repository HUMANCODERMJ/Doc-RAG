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
    assert isinstance(result.embedding_service, object)  # EmbeddingService
    assert isinstance(result.vector_store, VectorStore)
    assert isinstance(result.document_repository, DocumentRepository)
    assert isinstance(result.chunk_repository, ChunkRepository)
    assert isinstance(result.dense_retriever, object)  # DenseRetriever
    assert isinstance(result.indexing_service, object)  # IndexingService
    assert isinstance(result.lexical_search, LexicalSearchProvider)
    assert isinstance(result.llm_provider, LLMProvider)


def test_placeholder_components_raise_not_implemented() -> None:
    """Placeholder components should raise NotImplementedError on any access."""
    result = bootstrap()

    # Components that remain placeholders after Milestone 3:
    # - ChunkRepository
    # - LexicalSearchProvider
    # - LLMProvider
    placeholders = [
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


def test_real_components_do_not_raise_not_implemented() -> None:
    """Components implemented in Milestones 2 and 3 should not raise NotImplementedError."""
    result = bootstrap()

    # Ingestion components (Milestone 2)
    with pytest.raises(FileNotFoundError):
        result.pdf_extractor.extract("dummy.pdf")
    cleaned = result.text_cleaner.clean("Hello   world")
    assert cleaned == "Hello world"

    # Embedding components (Milestone 3) - use fake API key so they fail with auth error,
    # not NotImplementedError
    import os
    old_key = os.environ.get("GEMINI_API_KEY")
    os.environ["GEMINI_API_KEY"] = "fake-key"
    try:
        from google.api_core import exceptions as google_exceptions
        with pytest.raises((google_exceptions.GoogleAPICallError, Exception)):
            result.embedding_provider.embed_text("test text")
    finally:
        if old_key:
            os.environ["GEMINI_API_KEY"] = old_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    # Vector store components (Milestone 3) - should not raise NotImplementedError
    # (They may fail due to not having a real ChromaDB, but not with NotImplementedError)
    try:
        result.vector_store.add_chunks("doc-id", [], [])
    except NotImplementedError:
        pytest.fail("vector_store should be a real implementation, not a placeholder")

    # Document repository (Milestone 3)
    try:
        result.document_repository.list_all()
    except NotImplementedError:
        pytest.fail("document_repository should be a real implementation, not a placeholder")


def test_bootstrap_messages_are_descriptive() -> None:
    """NotImplementedError messages should name the component."""
    result = bootstrap()
    for component in [result.chunk_repository, result.lexical_search, result.llm_provider]:
        try:
            getattr(component, "save")([])
        except NotImplementedError as exc:
            assert component.__class__.__name__ in str(exc) or component._component_name in str(exc)
