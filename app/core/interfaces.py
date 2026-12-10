"""Abstract component interfaces (Protocols) for the document RAG system.

These protocols define implementation-agnostic contracts. Components that need
independent substitution or testing should implement one or more of these
protocols. No implementations are provided here — each protocol declares only
its responsibility, method signatures, input/output types, and expected failure
behavior.
"""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .models import (
    ContextBuilderResult,
    ContextChunk,
    Document,
    DocumentChunk,
    ExtractedPage,
    HybridChunkResult,
    RetrievedChunk,
    SourceReference,
)

if TYPE_CHECKING:
    from .config import Settings


@runtime_checkable
class PDFExtractor(Protocol):
    """Extract text page-by-page from a PDF file.

    Responsibility: read a PDF and yield ExtractedPage objects.
    Failure behavior: raises ValueError for invalid/corrupt PDFs.
    """

    def extract(self, file_path: str) -> list[ExtractedPage]: ...


@runtime_checkable
class TextCleaner(Protocol):
    """Clean and normalize extracted text.

    Responsibility: transform raw extracted text into cleaned text suitable for
    chunking (e.g. whitespace normalization, artifact removal).
    Failure behavior: raises ValueError if input text is empty or unprocessable.
    """

    def clean(self, text: str) -> str: ...


@runtime_checkable
class TextChunker(Protocol):
    """Split cleaned text into overlapping document chunks.

    Responsibility: divide text into DocumentChunk objects respecting page
    boundaries and size constraints.
    Failure behavior: raises ValueError for empty input or invalid parameters.
    """

    def chunk(
        self, document_id: str, pages: list[ExtractedPage]
    ) -> list[DocumentChunk]: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Generate vector embeddings for text.

    Responsibility: convert text (chunks or queries) into embedding vectors.
    Failure behavior: raises RuntimeError if the embedding service is
    unavailable or returns invalid embeddings.
    """

    def embed_text(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class VectorStore(Protocol):
    """Store and query vector embeddings.

    Responsibility: persist chunk embeddings and perform similarity search.
    Failure behavior: raises RuntimeError if the store is unavailable,
    misconfigured, or a query fails.
    """

    def add_chunks(
        self, document_id: str, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> None: ...

    def search(
        self, query_embedding: list[float], top_k: int
    ) -> list[tuple[DocumentChunk, float]]: ...

    def delete_document(self, document_id: str) -> None: ...

    def validate_configuration(self, settings: "Settings") -> None:
        """Validate that the current store configuration matches the expected settings.

        Args:
            settings: The current application settings to validate against.

        Raises:
            IncompatibleConfigurationError: If the store configuration is incompatible.
        """
        ...


@runtime_checkable
class DocumentRepository(Protocol):
    """Persist and retrieve document metadata records.

    Responsibility: CRUD operations on Document domain models.
    Failure behavior: raises KeyError if a document is not found;
    RuntimeError on storage errors.
    """

    def save(self, document: Document) -> None: ...

    def get(self, document_id: str) -> Document: ...

    def list_all(self) -> list[Document]: ...

    def update_status(self, document_id: str, status: str) -> None: ...


@runtime_checkable
class ChunkRepository(Protocol):
    """Persist and retrieve document chunk records.

    Responsibility: CRUD operations on DocumentChunk domain models.
    Failure behavior: raises KeyError if a chunk is not found;
    RuntimeError on storage errors.
    """

    def save(self, chunks: list[DocumentChunk]) -> None: ...

    def get_by_document(self, document_id: str) -> list[DocumentChunk]: ...

    def delete_by_document(self, document_id: str) -> None: ...


@runtime_checkable
class LexicalSearchProvider(Protocol):
    """Perform keyword-based (BM25/lexical) search over indexed chunks.

    Responsibility: index tokenized chunk text and return ranked keyword matches.
    Failure behavior: raises RuntimeError if the index is unavailable or
    corrupted.
    """

    def add_chunks(self, chunks: list[DocumentChunk]) -> None: ...

    def search(self, query: str, top_k: int) -> list[tuple[DocumentChunk, float]]: ...

    def remove_document(self, document_id: str) -> None: ...


@runtime_checkable
class HybridRetriever(Protocol):
    """Perform hybrid search combining dense and lexical retrieval with RRF fusion.

    Responsibility: coordinate dense and lexical retrievers, fuse results via RRF,
    and return ranked hybrid results with provenance.
    Failure behavior: raises RuntimeError if retrieval fails.
    """

    def retrieve(
        self,
        query: str,
        document_id: str | None = None,
        dense_top_k: int | None = None,
        lexical_top_k: int | None = None,
        final_top_k: int | None = None,
    ) -> list[HybridChunkResult]: ...


@runtime_checkable
class ContextBuilder(Protocol):
    """Build structured evidence context for LLM generation from hybrid retrieval results.

    Responsibility: select, trim, and structure hybrid retrieval results into
    a context suitable for LLM generation, respecting token budgets.
    Failure behavior: raises RuntimeError if context building fails.
    """

    def build(
        self,
        hybrid_results: list[HybridChunkResult],
        final_top_k: int | None = None,
        token_budget: int | None = None,
    ) -> ContextBuilderResult: ...


@runtime_checkable
class LLMProvider(Protocol):
    """Generate answers from a question and grounded context.

    Responsibility: produce an answer given a question and supporting context
    chunks retrieved from the document corpus.
    Failure behavior: raises RuntimeError if the LLM service is unavailable or
    returns an empty/invalid response.
    """

    def generate_answer(
        self, question: str, context_chunks: list[DocumentChunk]
    ) -> str: ...

    def generate_summary(self, text: str) -> str: ...
