"""Centralized exception hierarchy for the document RAG application.

All custom exceptions inherit from :class:`AppError`.  Exceptions are
lightweight and never swallow underlying errors — they capture and re-expose
the original exception via ``__cause__`` where appropriate.
"""


class AppError(Exception):
    """Base exception for all application-level errors."""

    def __init__(self, message: str = "", cause: Exception | None = None) -> None:
        super().__init__(message)
        if cause is not None:
            self.__cause__ = cause


class InvalidPDFError(AppError):
    """Raised when a PDF file is invalid, corrupt, or unreadable."""


class EmptyDocumentError(AppError):
    """Raised when a document contains no extractable text."""


class ChunkingError(AppError):
    """Raised when document chunking fails."""


class EmbeddingProviderError(AppError):
    """Raised when an embedding provider fails."""


class VectorStoreError(AppError):
    """Raised when a vector store operation fails."""


class LexicalIndexError(AppError):
    """Raised when a lexical index operation fails."""


class RetrievalError(AppError):
    """Raised when retrieval over indexed documents fails."""


class LLMGenerationError(AppError):
    """Raised when LLM answer or summary generation fails."""


class DocumentNotFoundError(AppError):
    """Raised when a requested document does not exist."""


class IncompatibleConfigurationError(AppError):
    """Raised when embedding/index configuration is incompatible."""
