"""Application bootstrap and dependency wiring.

This module is the composition root of the application. It is responsible for:

* Loading application configuration.
* Constructing infrastructure dependencies when implementations exist.
* Injecting dependencies into application services.
* Exposing initialized dependencies to the presentation layer.

For Milestone 1, infrastructure implementations do not yet exist, so placeholder
components are used. Accessing any placeholder raises ``NotImplementedError``
with a clear message. No Streamlit initialization occurs here.
"""

from dataclasses import dataclass
from typing import Any

from pydantic_settings import BaseSettings

from app.core.config import Settings, get_settings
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


class _PlaceholderComponent:
    """Base class for placeholder components that are not yet implemented."""

    def __init__(self, name: str) -> None:
        self._component_name = name

    def __getattr__(self, item: str) -> Any:
        raise NotImplementedError(
            f"{self._component_name} is not yet implemented "
            f"(method/attribute '{item} accessed)"
        )


class _PlaceholderPDFExtractor(_PlaceholderComponent, PDFExtractor):
    def extract(self, file_path: str) -> Any:
        raise NotImplementedError("PDFExtractor is not yet implemented")


class _PlaceholderTextCleaner(_PlaceholderComponent, TextCleaner):
    def clean(self, text: str) -> Any:
        raise NotImplementedError("TextCleaner is not yet implemented")


class _PlaceholderTextChunker(_PlaceholderComponent, TextChunker):
    def chunk(
        self, document_id: str, pages: list[Any]
    ) -> Any:
        raise NotImplementedError("TextChunker is not yet implemented")


class _PlaceholderEmbeddingProvider(_PlaceholderComponent, EmbeddingProvider):
    def embed_text(self, text: str) -> Any:
        raise NotImplementedError("EmbeddingProvider.embed_text is not yet implemented")

    def embed_batch(self, texts: list[str]) -> Any:
        raise NotImplementedError("EmbeddingProvider.embed_batch is not yet implemented")


class _PlaceholderVectorStore(_PlaceholderComponent, VectorStore):
    def add_chunks(
        self, document_id: str, chunks: list[Any], embeddings: list[list[float]]
    ) -> None:
        raise NotImplementedError("VectorStore.add_chunks is not yet implemented")

    def search(
        self, query_embedding: list[float], top_k: int
    ) -> Any:
        raise NotImplementedError("VectorStore.search is not yet implemented")

    def delete_document(self, document_id: str) -> None:
        raise NotImplementedError("VectorStore.delete_document is not yet implemented")


class _PlaceholderDocumentRepository(_PlaceholderComponent, DocumentRepository):
    def save(self, document: Any) -> None:
        raise NotImplementedError("DocumentRepository.save is not yet implemented")

    def get(self, document_id: str) -> Any:
        raise NotImplementedError("DocumentRepository.get is not yet implemented")

    def list_all(self) -> Any:
        raise NotImplementedError("DocumentRepository.list_all is not yet implemented")

    def update_status(self, document_id: str, status: str) -> None:
        raise NotImplementedError(
            "DocumentRepository.update_status is not yet implemented"
        )


class _PlaceholderChunkRepository(_PlaceholderComponent, ChunkRepository):
    def save(self, chunks: list[Any]) -> None:
        raise NotImplementedError("ChunkRepository.save is not yet implemented")

    def get_by_document(self, document_id: str) -> Any:
        raise NotImplementedError("ChunkRepository.get_by_document is not yet implemented")

    def delete_by_document(self, document_id: str) -> None:
        raise NotImplementedError(
            "ChunkRepository.delete_by_document is not yet implemented"
        )


class _PlaceholderLexicalSearchProvider(
    _PlaceholderComponent, LexicalSearchProvider
):
    def add_chunks(self, chunks: list[Any]) -> None:
        raise NotImplementedError("LexicalSearchProvider.add_chunks is not yet implemented")

    def search(self, query: str, top_k: int) -> Any:
        raise NotImplementedError(
            "LexicalSearchProvider.search is not yet implemented"
        )

    def remove_document(self, document_id: str) -> None:
        raise NotImplementedError(
            "LexicalSearchProvider.remove_document is not yet implemented"
        )


class _PlaceholderLLMProvider(_PlaceholderComponent, LLMProvider):
    def generate_answer(
        self, question: str, context_chunks: list[Any]
    ) -> Any:
        raise NotImplementedError("LLMProvider.generate_answer is not yet implemented")

    def generate_summary(self, text: str) -> Any:
        raise NotImplementedError("LLMProvider.generate_summary is not yet implemented")


@dataclass(frozen=True)
class BootstrapResult:
    """Result of the bootstrap composition.

    Holds the application settings and all infrastructure dependencies.
    Placeholders are used where concrete implementations do not yet exist.
    """

    settings: Settings
    pdf_extractor: PDFExtractor
    text_cleaner: TextCleaner
    text_chunker: TextChunker
    embedding_provider: EmbeddingProvider
    vector_store: VectorStore
    document_repository: DocumentRepository
    chunk_repository: ChunkRepository
    lexical_search: LexicalSearchProvider
    llm_provider: LLMProvider


def bootstrap() -> BootstrapResult:
    """Compose and return the application object graph.

    Loads application configuration, instantiates infrastructure dependencies
    (placeholder components where implementations are not yet available), and
    wires them together for consumption by the presentation layer.
    """
    settings = get_settings()

    return BootstrapResult(
        settings=settings,
        pdf_extractor=_PlaceholderPDFExtractor("PDFExtractor"),
        text_cleaner=_PlaceholderTextCleaner("TextCleaner"),
        text_chunker=_PlaceholderTextChunker("TextChunker"),
        embedding_provider=_PlaceholderEmbeddingProvider("EmbeddingProvider"),
        vector_store=_PlaceholderVectorStore("VectorStore"),
        document_repository=_PlaceholderDocumentRepository("DocumentRepository"),
        chunk_repository=_PlaceholderChunkRepository("ChunkRepository"),
        lexical_search=_PlaceholderLexicalSearchProvider("LexicalSearchProvider"),
        llm_provider=_PlaceholderLLMProvider("LLMProvider"),
    )
