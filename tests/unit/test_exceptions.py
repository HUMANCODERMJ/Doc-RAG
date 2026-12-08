"""Unit tests for custom exception inheritance."""

import pytest

from app.core.exceptions import (
    AppError,
    ChunkingError,
    DocumentNotFoundError,
    EmbeddingProviderError,
    EmptyDocumentError,
    IncompatibleConfigurationError,
    InvalidPDFError,
    LLMGenerationError,
    LexicalIndexError,
    RetrievalError,
    VectorStoreError,
)


def test_all_custom_exceptions_inherit_from_apperror() -> None:
    """Every custom exception must be a subclass of AppError."""
    custom_exceptions = [
        InvalidPDFError,
        EmptyDocumentError,
        ChunkingError,
        EmbeddingProviderError,
        VectorStoreError,
        LexicalIndexError,
        RetrievalError,
        LLMGenerationError,
        DocumentNotFoundError,
        IncompatibleConfigurationError,
    ]
    for exc in custom_exceptions:
        assert issubclass(exc, AppError)
        assert issubclass(exc, Exception)


def test_exceptions_can_be_instantiated_and_raised() -> None:
    """Each exception type should be instantiable and carry a message."""
    cases = [
        InvalidPDFError("corrupt header"),
        EmptyDocumentError("no text extracted"),
        ChunkingError("chunk size invalid"),
        EmbeddingProviderError("service unavailable"),
        VectorStoreError("connection failed"),
        LexicalIndexError("index corrupted"),
        RetrievalError("no candidates found"),
        LLMGenerationError("empty response"),
        DocumentNotFoundError("doc-123 not found"),
        IncompatibleConfigurationError("dimensions mismatch"),
    ]
    for exc in cases:
        assert isinstance(exc, AppError)
        assert isinstance(exc, Exception)
        assert str(exc)  # message is non-empty


def test_apperror_base_can_be_raised() -> None:
    """AppError itself should be usable as a base exception."""
    with pytest.raises(AppError):
        raise AppError("base application error")