"""ChromaDB vector store implementation.

Provides persistent vector storage and dense similarity search using ChromaDB.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any
from uuid import UUID

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import Settings, get_settings
from app.core.exceptions import IncompatibleConfigurationError, VectorStoreError
from app.core.interfaces import VectorStore
from app.core.models import DocumentChunk


logger = logging.getLogger(__name__)

# Metadata keys for index compatibility tracking
_INDEX_METADATA_KEY = "index_config"
_EXPECTED_CONFIG_VERSION = 1


class ChromaStore(VectorStore):
    """ChromaDB-backed vector store with embedding compatibility validation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: chromadb.PersistentClient | None = None
        self._collection: chromadb.Collection | None = None
        # Eagerly validate index compatibility to fail fast on config mismatch
        self._validate_collection_compatibility()

    def _get_client(self) -> chromadb.PersistentClient:
        """Get or create the ChromaDB persistent client."""
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=self._settings.chroma_persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._client

    def _get_collection(self) -> chromadb.Collection:
        """Get or create the ChromaDB collection with compatibility validation."""
        if self._collection is not None:
            return self._collection

        client = self._get_client()

        # Create or get collection with explicit distance metric
        self._collection = client.get_or_create_collection(
            name=self._settings.chroma_collection_name,
            metadata={"hnsw:space": self._settings.chroma_distance_metric},
        )

        # Validate distance metric after collection is created
        self._validate_collection_distance_metric()

        return self._collection

    def _validate_collection_compatibility(self) -> None:
        """Validate that the existing collection configuration matches current settings.

        This method is called eagerly during __init__. It only validates the
        index configuration file; distance metric validation is deferred to
        _validate_collection_distance_metric() which is called after collection
        creation in _get_collection().
        """
        try:
            # Check if stored index config file exists
            stored_config = self._read_stored_index_config()

            # If this is a fresh collection (no index config), we initialize it
            if stored_config is None:
                logger.info(
                    "Initializing new ChromaDB collection with index configuration"
                )
                self._write_index_metadata()
                return

            # Build current expected configuration
            current_config = {
                "embedding_model": self._settings.embedding_model_name,
                "embedding_dimensions": self._settings.embedding_dimensions,
                "distance_metric": self._settings.chroma_distance_metric,
                "task_type_document": self._settings.embedding_task_type,
                "task_type_query": self._settings.embedding_query_task_type,
                "config_version": _EXPECTED_CONFIG_VERSION,
            }

            # Compare configurations
            mismatches = []
            for key, expected_val in current_config.items():
                if key in stored_config and stored_config[key] != expected_val:
                    mismatches.append(
                        f"{key}: stored={stored_config[key]}, expected={expected_val}"
                    )

            if mismatches:
                raise IncompatibleConfigurationError(
                    "ChromaDB collection has incompatible configuration. "
                    "Reindexing is required. "
                    f"Mismatches: {'; '.join(mismatches)}"
                )

            logger.debug("ChromaDB collection configuration validated successfully")

        except IncompatibleConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to validate collection compatibility: {exc}", cause=exc
            ) from exc

    def validate_configuration(self, settings: Settings) -> None:
        """Validate that the current ChromaDB collection configuration matches the expected settings.

        This method can be called before mutating operations to ensure the store
        configuration is compatible with the current application settings.

        Args:
            settings: The current application settings to validate against.

        Raises:
            IncompatibleConfigurationError: If the store configuration is incompatible.
        """
        # Create a temporary ChromaStore with the provided settings to validate against
        # the existing collection configuration without modifying this instance's settings.
        import json

        # Read the stored index config directly
        import os
        metadata_path = os.path.join(
            settings.chroma_persist_directory,
            f"{settings.chroma_collection_name}_index_config.json"
        )

        if not os.path.exists(metadata_path):
            # No stored config - compatible by definition (will create new)
            return

        try:
            with open(metadata_path, "r") as f:
                stored_config = json.load(f)
        except Exception:
            # If we can't read the config, assume compatible (will error on actual access)
            return

        # Build current expected configuration
        current_config = {
            "embedding_model": settings.embedding_model_name,
            "embedding_dimensions": settings.embedding_dimensions,
            "distance_metric": settings.chroma_distance_metric,
            "task_type_document": settings.embedding_task_type,
            "task_type_query": settings.embedding_query_task_type,
            "config_version": _EXPECTED_CONFIG_VERSION,
        }

        # Compare configurations
        mismatches = []
        for key, expected_val in current_config.items():
            if key in stored_config and stored_config[key] != expected_val:
                mismatches.append(
                    f"{key}: stored={stored_config[key]}, expected={expected_val}"
                )

        if mismatches:
            raise IncompatibleConfigurationError(
                "ChromaDB collection has incompatible configuration. "
                "Reindexing is required. "
                f"Mismatches: {'; '.join(mismatches)}"
            )

        # Also validate distance metric from ChromaDB collection metadata if accessible
        # (This requires an active collection, so we just check the stored config)

    def _metadata_to_chunk(
        self, doc: str, metadata: dict[str, Any], embedding: list[float]
    ) -> DocumentChunk:
        """Reconstruct DocumentChunk from ChromaDB stored data.

        Note: We don't store the full text in metadata (it's stored as the Chroma document),
        so we reconstruct it from the document field.
        ChromaDB returns metadata values as strings, so we convert them appropriately.
        """
        return DocumentChunk(
            chunk_id=UUID(str(metadata["chunk_id"])),
            document_id=UUID(str(metadata["document_id"])),
            chunk_index=int(metadata["chunk_index"]),
            page_start=int(metadata["page_start"]),
            page_end=int(metadata["page_end"]),
            text=doc,
            approximate_token_count=int(metadata["approximate_token_count"]),
        )

    def _validate_collection_distance_metric(self) -> None:
        """Validate distance metric matches collection metadata (called after collection creation)."""
        try:
            if self._collection is not None:
                collection_meta = self._collection.metadata or {}
                stored_distance = collection_meta.get("hnsw:space")
                if stored_distance and stored_distance != self._settings.chroma_distance_metric:
                    raise IncompatibleConfigurationError(
                        "ChromaDB collection has incompatible configuration. "
                        "Reindexing is required. "
                        f"Mismatches: distance_metric: stored={stored_distance}, expected={self._settings.chroma_distance_metric}"
                    )
        except IncompatibleConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to validate distance metric: {exc}", cause=exc
            ) from exc

    def _get_index_metadata_path(self) -> Path:
        """Get the path to the index metadata file."""
        from pathlib import Path
        return Path(self._settings.chroma_persist_directory) / f"{self._settings.chroma_collection_name}_index_config.json"

    def _write_index_metadata(self) -> None:
        """Write current configuration to a JSON file alongside ChromaDB data."""
        import json
        from pathlib import Path

        current_config = {
            "embedding_model": self._settings.embedding_model_name,
            "embedding_dimensions": self._settings.embedding_dimensions,
            "distance_metric": self._settings.chroma_distance_metric,
            "task_type_document": self._settings.embedding_task_type,
            "task_type_query": self._settings.embedding_query_task_type,
            "config_version": _EXPECTED_CONFIG_VERSION,
        }

        metadata_path = self._get_index_metadata_path()
        metadata_path.write_text(json.dumps(current_config))

    def _read_stored_index_config(self) -> dict[str, Any] | None:
        """Read the stored index configuration from the JSON file."""
        import json
        from pathlib import Path

        metadata_path = self._get_index_metadata_path()
        if not metadata_path.exists():
            return None
        try:
            return json.loads(metadata_path.read_text())
        except Exception:
            return None

    def _chunk_to_metadata(self, chunk: DocumentChunk) -> dict[str, Any]:
        """Convert DocumentChunk to ChromaDB metadata dict."""
        return {
            "document_id": str(chunk.document_id),
            "chunk_id": str(chunk.chunk_id),
            "chunk_index": chunk.chunk_index,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "approximate_token_count": chunk.approximate_token_count,
        }

    def _metadata_to_chunk(
        self, doc: str, metadata: dict[str, Any], embedding: list[float]
    ) -> DocumentChunk:
        """Reconstruct DocumentChunk from ChromaDB stored data.

        Note: We don't store the full text in metadata (it's stored as the Chroma document),
        so we reconstruct it from the document field.
        ChromaDB returns metadata values as strings, so we convert them appropriately.
        """
        return DocumentChunk(
            chunk_id=UUID(str(metadata["chunk_id"])),
            document_id=UUID(str(metadata["document_id"])),
            chunk_index=int(metadata["chunk_index"]),
            page_start=int(metadata["page_start"]),
            page_end=int(metadata["page_end"]),
            text=doc,
            approximate_token_count=int(metadata["approximate_token_count"]),
        )

    def add_chunks(
        self, document_id: str, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> None:
        """Add document chunks with their embeddings to the store.

        Args:
            document_id: UUID of the document.
            chunks: List of DocumentChunk objects.
            embeddings: List of embedding vectors corresponding to chunks.

        Raises:
            VectorStoreError: If the operation fails.
            IncompatibleConfigurationError: If embedding dimensions don't match collection.
        """
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})",
                cause=ValueError("count mismatch"),
            )

        # Validate dimensions
        expected_dim = self._settings.embedding_dimensions
        for i, emb in enumerate(embeddings):
            if len(emb) != expected_dim:
                raise VectorStoreError(
                    f"Embedding {i} has dimension {len(emb)} but {expected_dim} expected",
                    cause=ValueError("dimension mismatch"),
                )

        collection = self._get_collection()

        # Prepare data for ChromaDB
        ids = [str(chunk.chunk_id) for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [self._chunk_to_metadata(chunk) for chunk in chunks]

        try:
            # Use upsert to handle duplicate IDs safely
            collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            logger.info(
                "Stored %d chunks for document %s in ChromaDB", len(chunks), document_id
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to add chunks to ChromaDB: {exc}", cause=exc
            ) from exc

    def search(
        self, query_embedding: list[float], top_k: int, document_id: str | None = None
    ) -> list[tuple[DocumentChunk, float]]:
        """Search for similar chunks using dense vector similarity.

        Args:
            query_embedding: Query vector.
            top_k: Number of results to return.
            document_id: Optional document ID to filter results.

        Returns:
            List of (DocumentChunk, distance) tuples, ranked by similarity (best first).

        Raises:
            VectorStoreError: If the search fails.
        """
        if len(query_embedding) != self._settings.embedding_dimensions:
            raise VectorStoreError(
                f"Query embedding dimension {len(query_embedding)} "
                f"!= expected {self._settings.embedding_dimensions}",
                cause=ValueError("dimension mismatch"),
            )

        collection = self._get_collection()

        # Build where filter for document_id
        where_filter = {"document_id": document_id} if document_id else None

        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "embeddings", "distances"],
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"ChromaDB query failed: {exc}", cause=exc
            ) from exc

        # Convert results to (DocumentChunk, distance) tuples
        out: list[tuple[DocumentChunk, float]] = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                doc = results["documents"][0][i]
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]
                # ChromaDB returns distances (lower is better for cosine/L2)
                # We'll keep as distance for now; caller can convert if needed
                chunk = self._metadata_to_chunk(doc, metadata, [])
                out.append((chunk, distance))

        return out

    def delete_document(self, document_id: str) -> None:
        """Delete all chunks belonging to a document.

        Args:
            document_id: UUID of the document to delete.

        Raises:
            VectorStoreError: If the deletion fails.
        """
        collection = self._get_collection()

        try:
            # First query to get all IDs for this document
            results = collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            if results["ids"]:
                collection.delete(ids=results["ids"])
                logger.info("Deleted document %s from ChromaDB", document_id)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to delete document from ChromaDB: {exc}", cause=exc
            ) from exc

    def get_document_chunks(self, document_id: str) -> list[DocumentChunk]:
        """Retrieve all chunks for a document (for reprocessing scenarios).

        Args:
            document_id: UUID of the document.

        Returns:
            List of DocumentChunk objects.

        Raises:
            VectorStoreError: If the retrieval fails.
        """
        collection = self._get_collection()

        try:
            results = collection.get(
                where={"document_id": document_id},
                include=["documents", "metadatas"],
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to get document chunks from ChromaDB: {exc}", cause=exc
            ) from exc

        out: list[DocumentChunk] = []
        if results["ids"]:
            for i, chunk_id in enumerate(results["ids"]):
                doc = results["documents"][i]
                metadata = results["metadatas"][i]
                chunk = self._metadata_to_chunk(doc, metadata, [])
                out.append(chunk)
        return out

    def document_chunk_count(self, document_id: str) -> int:
        """Get the number of chunks stored for a document.

        Args:
            document_id: UUID of the document.

        Returns:
            Number of chunks.
        """
        collection = self._get_collection()

        try:
            results = collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            return len(results["ids"])
        except Exception:  # noqa: BLE001
            return 0


def create_chroma_store(settings: Settings | None = None) -> VectorStore:
    """Factory that returns a :class:`VectorStore` implementation backed by ChromaDB."""
    return ChromaStore(settings=settings)