"""Application bootstrap and dependency wiring.

This module is the composition root of the application. It is responsible for:

* Loading application configuration.
* Constructing infrastructure dependencies when implementations exist.
* Injecting dependencies into application services.
* Exposing initialized dependencies to the presentation layer.

No Streamlit initialization occurs here.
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
from app.embeddings.embedding_client import create_embedding_client
from app.embeddings.embedding_service import create_embedding_service
from app.generation.gemini_client import create_generation_client
from app.generation.prompt_builder import create_prompt_builder
from app.generation.answer_generator import create_answer_generator
from app.ingestion.chunker import create_text_chunker
from app.ingestion.pdf_extractor import create_pdf_extractor
from app.ingestion.text_cleaner import create_text_cleaner
from app.retrieval.bm25_index import create_bm25_index
from app.retrieval.dense_retriever import create_dense_retriever
from app.retrieval.lexical_retriever import create_lexical_retriever
from app.retrieval.hybrid_retriever import create_hybrid_retriever
from app.retrieval.rrf import create_rrf
from app.retrieval.context_builder import create_context_builder
from app.generation.answer_generator import create_answer_generator
from app.services.indexing_service import create_indexing_service
from app.storage.chroma_store import create_chroma_store
from app.storage.document_store import create_document_store


class _PlaceholderComponent:
    """Base class for placeholder components that are not yet implemented."""

    def __init__(self, name: str) -> None:
        self._component_name = name

    def __getattr__(self, item: str) -> Any:
        raise NotImplementedError(
            f"{self._component_name} is not yet implemented "
            f"(method/attribute '{item} accessed)"
        )


class _PlaceholderLLMProvider(_PlaceholderComponent, LLMProvider):
    def generate_answer(
        self, question: str, context_chunks: list[Any]
    ) -> Any:
        raise NotImplementedError("LLMProvider.generate_answer is not yet implemented")

    def generate_summary(self, text: str) -> Any:
        raise NotImplementedError("LLMProvider.generate_summary is not yet implemented")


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


class _PlaceholderChunkRepository(_PlaceholderComponent, ChunkRepository):
    def save(self, chunks: list[Any]) -> None:
        raise NotImplementedError("ChunkRepository.save is not yet implemented")

    def get_by_document(self, document_id: str) -> Any:
        raise NotImplementedError("ChunkRepository.get_by_document is not not yet implemented")

    def delete_by_document(self, document_id: str) -> None:
        raise NotImplementedError(
            "ChunkRepository.delete_by_document is not yet implemented"
        )


@dataclass(frozen=True)
class BootstrapResult:
    """Result of the bootstrap composition.

    Holds the application settings and all infrastructure dependencies.
    Concrete implementations are used for ingestion, embedding, storage,
    and retrieval components; placeholders remain for components not yet built.
    """

    settings: Settings
    pdf_extractor: PDFExtractor
    text_cleaner: TextCleaner
    text_chunker: TextChunker
    embedding_provider: EmbeddingProvider
    embedding_service: Any  # EmbeddingService
    vector_store: VectorStore
    document_repository: DocumentRepository
    chunk_repository: ChunkRepository
    dense_retriever: Any  # DenseRetriever
    lexical_retriever: Any  # LexicalRetriever
    bm25_index: Any  # BM25Index
    rrf: Any  # ReciprocalRankFusion
    hybrid_retriever: Any  # HybridRetriever
    context_builder: Any  # ContextBuilder
    generation_client: Any  # _GeminiGenerationClient
    prompt_builder: Any  # PromptBuilder
    answer_generator: Any  # AnswerGenerator
    indexing_service: Any  # IndexingService
    lexical_search: LexicalSearchProvider
    llm_provider: LLMProvider


def bootstrap() -> BootstrapResult:
    """Compose and return the application object graph.

    Loads application configuration, instantiates concrete components for
    ingestion, embedding, vector storage, dense retrieval, lexical retrieval,
    hybrid retrieval, and context building. Wires them together for
    consumption by the presentation layer.
    """
    settings = get_settings()

    # Concrete ingestion components
    pdf_extractor = create_pdf_extractor()
    text_cleaner = create_text_cleaner()
    text_chunker = create_text_chunker(settings=settings)

    # Concrete embedding components
    embedding_provider = create_embedding_client(settings=settings)
    embedding_service = create_embedding_service(
        embedding_provider=embedding_provider, settings=settings
    )

    # Concrete storage components
    vector_store = create_chroma_store(settings=settings)
    document_repository = create_document_store(settings=settings)

    # Concrete lexical retrieval components
    bm25_index = create_bm25_index(settings=settings)
    lexical_retriever = create_lexical_retriever(bm25_index, settings=settings)

    # Concrete retrieval components
    dense_retriever = create_dense_retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=settings,
    )
    lexical_search = lexical_retriever  # LexicalRetriever implements LexicalSearchProvider

    # Concrete hybrid retrieval components
    rrf = create_rrf(settings=settings)
    hybrid_retriever = create_hybrid_retriever(
        dense_retriever=dense_retriever,
        lexical_retriever=lexical_retriever,
        rrf=create_rrf(settings=settings),
        settings=settings,
    )
    context_builder = create_context_builder(settings=settings)

    # Concrete generation components
    generation_client = create_generation_client(settings=settings)
    prompt_builder = create_prompt_builder(settings=settings)
    answer_generator = create_answer_generator(
        hybrid_retriever=create_hybrid_retriever(
            dense_retriever=dense_retriever,
            lexical_retriever=lexical_retriever,
            rrf=create_rrf(settings=settings),
            settings=settings,
        ),
        context_builder=create_context_builder(settings=settings),
        llm_provider=create_generation_client(settings=settings),
        settings=settings,
    )

    # Concrete indexing service (with lexical search)
    indexing_service = create_indexing_service(
        ingestion_service=None,  # Will use defaults
        embedding_service=embedding_service,
        vector_store=vector_store,
        document_repository=document_repository,
        lexical_search=lexical_retriever,  # LexicalRetriever implements LexicalSearchProvider
        settings=settings,
    )

    return BootstrapResult(
        settings=settings,
        pdf_extractor=pdf_extractor,
        text_cleaner=text_cleaner,
        text_chunker=text_chunker,
        embedding_provider=embedding_provider,
        embedding_service=embedding_service,
        vector_store=vector_store,
        document_repository=document_repository,
        chunk_repository=_PlaceholderChunkRepository("ChunkRepository"),
        dense_retriever=dense_retriever,
        lexical_retriever=lexical_retriever,
        bm25_index=bm25_index,
    rrf=create_rrf(settings=settings),
        hybrid_retriever=create_hybrid_retriever(
            dense_retriever=dense_retriever,
            lexical_retriever=lexical_retriever,
            rrf=create_rrf(settings=settings),
            settings=settings,
        ),
        context_builder=create_context_builder(settings=settings),
        generation_client=create_generation_client(settings=settings),
        prompt_builder=create_prompt_builder(settings=settings),
        answer_generator=create_answer_generator(
            hybrid_retriever=create_hybrid_retriever(
                dense_retriever=dense_retriever,
                lexical_retriever=lexical_retriever,
                rrf=create_rrf(settings=settings),
                settings=settings,
            ),
            context_builder=create_context_builder(settings=settings),
            llm_provider=create_generation_client(settings=settings),
            settings=settings,
        ),
        indexing_service=indexing_service,
        lexical_search=lexical_search,
        llm_provider=_PlaceholderLLMProvider("LLMProvider"),
    )
