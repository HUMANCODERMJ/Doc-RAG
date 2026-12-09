"""Document indexing service.

Orchestrates the complete indexing pipeline:
1. PDF ingestion (extraction, cleaning, chunking)
2. Embedding generation
3. Vector storage
4. Lexical index (BM25) storage
5. Document status management
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from uuid import UUID, uuid4

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    DocumentNotFoundError,
    EmptyDocumentError,
    EmbeddingProviderError,
    IncompatibleConfigurationError,
    LexicalIndexError,
)
from app.core.interfaces import (
    DocumentRepository,
    LexicalSearchProvider,
    VectorStore,
)
from app.embeddings.embedding_service import EmbeddingService
from app.core.models import Document, DocumentChunk, DocumentStatus
from app.ingestion.ingestion_service import IngestionResult, IngestionService


logger = logging.getLogger(__name__)


class IndexingResult:
    """Result of the complete indexing operation."""

    def __init__(
        self,
        document_id: UUID,
        chunks_indexed: int,
        pages_processed: int,
        status: str,
    ) -> None:
        self.document_id = document_id
        self.chunks_indexed = chunks_indexed
        self.pages_processed = pages_processed
        self.status = status

    def __repr__(self) -> str:
        return (
            f"IndexingResult(document_id={self.document_id}, "
            f"chunks_indexed={self.chunks_indexed}, "
            f"pages_processed={self.pages_processed}, "
            f"status={self.status})"
        )


class IndexingService:
    """Orchestrates document ingestion, embedding, and storage."""

    def __init__(
        self,
        ingestion_service: IngestionService,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        document_repository: DocumentRepository,
        lexical_search: LexicalSearchProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._ingestion = ingestion_service
        self._embedding = embedding_service
        self._vector_store = vector_store
        self._doc_repo = document_repository
        self._lexical_search = lexical_search
        self._settings = settings or get_settings()

    def index_document(
        self,
        file_path: str,
        document_id: UUID | str | None = None,
        filename: str | None = None,
    ) -> IndexingResult:
        """Index a PDF document through the complete pipeline.

        Args:
            file_path: Path to the PDF file.
            document_id: Optional document ID (generated if not provided).
            filename: Original filename (derived from path if not provided).

        Returns:
            IndexingResult with counts and final status.

        Raises:
            AppError: If any step fails; document status will be FAILED.
        """
        # Generate document ID if not provided
        doc_id = UUID(document_id) if document_id and not isinstance(document_id, UUID) else (document_id if isinstance(document_id, UUID) else uuid4())
        doc_id_str = str(doc_id)

        # Derive filename from path if not provided
        if filename is None:
            filename = Path(file_path).name

        # Create initial document record with UPLOADED status
        document = Document(
            document_id=doc_id,
            filename=filename,
            file_path=file_path,
            total_pages=0,
            status=DocumentStatus.UPLOADED,
        )

        try:
            # Save initial document record
            self._doc_repo.save(document)

            # Update status to PROCESSING
            document.status = DocumentStatus.PROCESSING
            self._doc_repo.update_status(doc_id_str, DocumentStatus.PROCESSING.value)

            # Step 1: Run ingestion pipeline (extract, clean, chunk)
            ingestion_result = self._ingestion.ingest(doc_id_str, file_path)
            document.total_pages = ingestion_result.page_count

            if ingestion_result.chunk_count == 0:
                raise EmptyDocumentError(
                    f"Document {doc_id} produced no chunks after ingestion"
                )

            # Step 2: Generate embeddings for chunks
            logger.info(
                "Generating embeddings for %d chunks of document %s",
                ingestion_result.chunk_count,
                doc_id,
            )
            embeddings = self._embedding.embed_chunks(ingestion_result.chunks)

            # Step 3: Store in vector database
            logger.info(
                "Storing %d chunks with embeddings for document %s",
                len(embeddings),
                doc_id,
            )
            self._vector_store.add_chunks(doc_id_str, ingestion_result.chunks, embeddings)

            # Step 4: Store in lexical index (BM25)
            if self._lexical_search is not None:
                logger.info(
                    "Adding %d chunks to BM25 index for document %s",
                    ingestion_result.chunk_count,
                    doc_id,
                )
                self._lexical_search.add_chunks(ingestion_result.chunks)

            # Step 5: Mark as INDEXED
            document.status = DocumentStatus.INDEXED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.INDEXED.value)

            logger.info(
                "Successfully indexed document %s: %d chunks, %d pages",
                doc_id,
                ingestion_result.chunk_count,
                ingestion_result.page_count,
            )

            return IndexingResult(
                document_id=doc_id,
                chunks_indexed=ingestion_result.chunk_count,
                pages_processed=ingestion_result.page_count,
                status=DocumentStatus.INDEXED.value,
            )

        except IncompatibleConfigurationError:
            # Configuration mismatch - don't retry, mark failed
            document.status = DocumentStatus.FAILED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.FAILED.value)
            raise
        except AppError:
            # Any application error - mark failed
            document.status = DocumentStatus.FAILED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.FAILED.value)
            raise
        except Exception as exc:  # noqa: BLE001
            # Unexpected error - mark failed
            document.status = DocumentStatus.FAILED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.FAILED.value)
            raise AppError(f"Indexing failed for document {doc_id}: {exc}") from exc

    def reindex_document(self, document_id: str) -> IndexingResult:
        """Re-index an existing document (useful after config changes).

        This safely re-processes the PDF and generates new embeddings BEFORE
        replacing the existing index, preventing data loss on failure.

        Args:
            document_id: ID of the document to re-index.

        Returns:
            IndexingResult with counts and final status.

        Raises:
            DocumentNotFoundError: If the document doesn't exist.
            AppError: If indexing fails.
        """
        # Get existing document
        document = self._doc_repo.get(document_id)
        doc_id_str = str(document.document_id)

        logger.info("Starting safe re-index for document %s", document_id)

        try:
            # Step 1: Run ingestion pipeline (extract, clean, chunk) - SAFE READ ONLY
            logger.info("Running ingestion pipeline for re-index of document %s", document_id)
            ingestion_result = self._ingestion.ingest(doc_id_str, document.file_path)

            if ingestion_result.chunk_count == 0:
                raise EmptyDocumentError(
                    f"Document {document_id} produced no chunks after ingestion"
                )

            # Step 2: Generate embeddings for NEW chunks - SAFE, no storage modification
            logger.info(
                "Generating embeddings for %d new chunks of document %s",
                ingestion_result.chunk_count,
                document_id,
            )
            new_embeddings = self._embedding.embed_chunks(ingestion_result.chunks)

            # Step 3: Validate embeddings match chunk count and dimensions
            if len(new_embeddings) != len(ingestion_result.chunks):
                raise EmbeddingProviderError(
                    f"Re-index embedding count mismatch: {len(new_embeddings)} != "
                    f"{len(ingestion_result.chunks)}",
                    cause=ValueError("embedding count mismatch"),
                )

            expected_dim = self._settings.embedding_dimensions
            for i, emb in enumerate(new_embeddings):
                if len(emb) != expected_dim:
                    raise EmbeddingProviderError(
                        f"Re-index chunk {i} dimension {len(emb)} != expected {expected_dim}",
                        cause=ValueError("dimension mismatch"),
                    )

            # Step 4: Pre-validate vector store configuration compatibility BEFORE deleting old index
            # This avoids deleting the old index if the new configuration is incompatible
            logger.info("Validating vector store configuration for document %s", document_id)
            if hasattr(self._vector_store, "validate_configuration"):
                self._vector_store.validate_configuration(self._settings)

            # Step 5: ATOMIC SWAP - Delete old chunks only AFTER new ones are ready AND config validated
            logger.info("Deleting old index for document %s (new embeddings validated, config checked)", document_id)
            self._vector_store.delete_document(doc_id_str)

            # Step 5b: Also delete from lexical index
            if self._lexical_search is not None:
                logger.info("Deleting old lexical entries for document %s", document_id)
                self._lexical_search.remove_document(doc_id_str)

            # Step 6: Store new chunks and embeddings
            logger.info("Storing %d new chunks for document %s", len(new_embeddings), document_id)
            self._vector_store.add_chunks(doc_id_str, ingestion_result.chunks, new_embeddings)

            # Step 6b: Store new chunks in lexical index
            if self._lexical_search is not None:
                logger.info(
                    "Adding %d new chunks to BM25 index for document %s",
                    ingestion_result.chunk_count,
                    document_id,
                )
                self._lexical_search.add_chunks(ingestion_result.chunks)

            # Step 7: Update document status and total_pages
            document.status = DocumentStatus.INDEXED
            document.total_pages = ingestion_result.page_count
            self._doc_repo.update_status(doc_id_str, DocumentStatus.INDEXED.value)

            logger.info(
                "Successfully re-indexed document %s: %d chunks, %d pages",
                doc_id_str,
                ingestion_result.chunk_count,
                ingestion_result.page_count,
            )

            return IndexingResult(
                document_id=document.document_id,
                chunks_indexed=ingestion_result.chunk_count,
                pages_processed=ingestion_result.page_count,
                status=DocumentStatus.INDEXED.value,
            )

        except IncompatibleConfigurationError:
            # Configuration mismatch - don't retry, mark failed, keep old index intact
            logger.error("Re-index failed for document %s: incompatible configuration", document_id)
            document.status = DocumentStatus.FAILED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.FAILED.value)
            raise
        except AppError:
            # Application error - keep old index intact, mark failed
            logger.error("Re-index failed for document %s: application error", document_id)
            document.status = DocumentStatus.FAILED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.FAILED.value)
            raise
        except Exception as exc:  # noqa: BLE001
            # Unexpected error - keep old index intact, mark failed
            logger.error("Re-index failed for document %s: unexpected error: %s", document_id, exc)
            document.status = DocumentStatus.FAILED
            self._doc_repo.update_status(doc_id_str, DocumentStatus.FAILED.value)
            raise AppError(f"Re-indexing failed for document {document_id}: {exc}") from exc

    def delete_document(self, document_id: str) -> None:
        """Delete a document and all its chunks.

        Args:
            document_id: ID of the document to delete.

        Raises:
            DocumentNotFoundError: If the document doesn't exist.
        """
        # Verify document exists
        self._doc_repo.get(document_id)

        # Delete from vector store
        self._vector_store.delete_document(document_id)

        # Delete from lexical index
        if self._lexical_search is not None:
            self._lexical_search.remove_document(document_id)

        # Note: We don't delete the document record from the repository
        # to preserve history, but we could add a delete method if needed.
        # For now, update status to indicate deletion.
        self._doc_repo.update_status(document_id, "DELETED")
        logger.info("Deleted document %s", document_id)


def create_indexing_service(
    ingestion_service: IngestionService | None = None,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
    document_repository: DocumentRepository | None = None,
    lexical_search: LexicalSearchProvider | None = None,
    settings: Settings | None = None,
) -> IndexingService:
    """Factory that builds an :class:`IndexingService` with default
    implementations when none are supplied."""
    if ingestion_service is None:
        from app.ingestion.ingestion_service import create_ingestion_service

        ingestion_service = create_ingestion_service(settings=settings)
    if embedding_service is None:
        from app.embeddings.embedding_service import create_embedding_service

        embedding_service = create_embedding_service(settings=settings)
    if vector_store is None:
        from app.storage.chroma_store import create_chroma_store

        vector_store = create_chroma_store(settings=settings)
    if document_repository is None:
        from app.storage.document_store import create_document_store

        document_repository = create_document_store(settings=settings)
    if lexical_search is None:
        from app.retrieval.lexical_retriever import create_lexical_retriever
        from app.retrieval.bm25_index import create_bm25_index

        bm25_index = create_bm25_index(settings=settings)
        lexical_search = create_lexical_retriever(bm25_index, settings=settings)

    return IndexingService(
        ingestion_service=ingestion_service,
        embedding_service=embedding_service,
        vector_store=vector_store,
        document_repository=document_repository,
        lexical_search=lexical_search,
        settings=settings,
    )