"""Document metadata storage implementation.

Provides simple persistent document metadata storage using JSON files.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import DocumentNotFoundError, VectorStoreError
from app.core.interfaces import DocumentRepository
from app.core.models import Document, DocumentStatus


logger = logging.getLogger(__name__)


class DocumentStore(DocumentRepository):
    """File-based document metadata store."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._storage_dir = Path(self._settings.pdf_upload_directory)
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._index_file = self._storage_dir / "documents_index.json"

    def _load_index(self) -> dict[str, dict[str, Any]]:
        """Load the document index from disk."""
        if not self._index_file.exists():
            return {}
        try:
            with open(self._index_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to load document index: {exc}", cause=exc
            ) from exc

    def _save_index(self, index: dict[str, dict[str, Any]]) -> None:
        """Save the document index to disk."""
        try:
            with open(self._index_file, "w", encoding="utf-8") as f:
                json.dump(index, f, default=str, indent=2)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                f"Failed to save document index: {exc}", cause=exc
            ) from exc

    def _doc_to_dict(self, doc: Document) -> dict[str, Any]:
        """Convert Document to dict for storage."""
        return {
            "document_id": str(doc.document_id),
            "filename": doc.filename,
            "file_path": doc.file_path,
            "total_pages": doc.total_pages,
            "status": doc.status.value,
            "created_at": doc.created_at.isoformat(),
        }

    def _dict_to_doc(self, data: dict[str, Any]) -> Document:
        """Convert dict to Document."""
        return Document(
            document_id=UUID(data["document_id"]),
            filename=data["filename"],
            file_path=data["file_path"],
            total_pages=data["total_pages"],
            status=DocumentStatus(data["status"]),
            # Handle both string and datetime for created_at
            created_at=(
                data["created_at"]
                if isinstance(data["created_at"], str)
                else data["created_at"]
            ),
        )

    def save(self, document: Document) -> None:
        """Save or update a document record."""
        index = self._load_index()
        index[str(document.document_id)] = self._doc_to_dict(document)
        self._save_index(index)
        logger.info("Saved document %s to index", document.document_id)

    def get(self, document_id: str) -> Document:
        """Retrieve a document by ID.

        Raises:
            DocumentNotFoundError: If the document doesn't exist.
        """
        index = self._load_index()
        doc_id = str(document_id)
        if doc_id not in index:
            raise DocumentNotFoundError(f"Document {doc_id} not found")
        return self._dict_to_doc(index[doc_id])

    def list_all(self) -> list[Document]:
        """List all documents."""
        index = self._load_index()
        return [self._dict_to_doc(data) for data in index.values()]

    def update_status(self, document_id: str, status: str) -> None:
        """Update a document's status."""
        index = self._load_index()
        doc_id = str(document_id)
        if doc_id not in index:
            raise DocumentNotFoundError(f"Document {doc_id} not found")
        # Validate status
        try:
            DocumentStatus(status)
        except ValueError as exc:
            raise ValueError(f"Invalid document status: {status}") from exc
        index[doc_id]["status"] = status
        self._save_index(index)
        logger.info("Updated document %s status to %s", doc_id, status)


def create_document_store(settings: Settings | None = None) -> DocumentRepository:
    """Factory that returns a :class:`DocumentRepository` implementation."""
    return DocumentStore(settings=settings)