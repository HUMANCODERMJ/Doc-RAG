"""Typed, validated domain models for the document RAG system.

All models are Pydantic BaseModel subclasses. They are intentionally free of
infrastructure dependencies (Streamlit, ChromaDB, Gemini, etc.) so they can be
used by both domain services and future infrastructure layers.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


class DocumentStatus(str, Enum):
    """Lifecycle status of an uploaded document."""

    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    INDEXED = "INDEXED"
    FAILED = "FAILED"


class Document(BaseModel):
    """A document uploaded into the system."""

    document_id: UUID = Field(default_factory=uuid4)
    filename: str = Field(..., min_length=1, description="Original file name")
    file_path: str = Field(..., min_length=1, description="Stored file path")
    total_pages: int = Field(default=0, ge=0, description="Total number of pages")
    status: DocumentStatus = Field(default=DocumentStatus.UPLOADED)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("filename")
    @classmethod
    def _filename_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("filename must not be empty or whitespace-only")
        return v.strip()


class ExtractedPage(BaseModel):
    """Text extracted from a single page of a document.

    Empty or whitespace-only text is permitted to preserve page numbering
    for pages that contain no extractable content.
    """

    document_id: UUID
    page_number: int = Field(..., ge=1, description="One-based page number")
    text: str = Field(default="", description="Extracted page text")

    @field_validator("text")
    @classmethod
    def _text_not_none(cls, v: str | None) -> str:
        if v is None or not v.strip():
            return ""
        return v


class DocumentChunk(BaseModel):
    """A chunk of text derived from a document."""

    chunk_id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    chunk_index: int = Field(..., ge=0, description="Zero-based index within the document")
    page_start: int = Field(..., ge=1, description="First page covered by this chunk")
    page_end: int = Field(..., ge=1, description="Last page covered by this chunk")
    text: str = Field(..., description="Chunk text content")
    approximate_token_count: int = Field(
        default=0, ge=0, description="Approximate token count estimate"
    )

    @field_validator("page_end")
    @classmethod
    def _page_end_gte_page_start(cls, v: int, info) -> int:
        if info.data.get("page_start") is not None and v < info.data["page_start"]:
            raise ValueError("page_end must be greater than or equal to page_start")
        return v

    @field_validator("text")
    @classmethod
    def _text_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("chunk text must not be empty")
        return v


class RetrievedChunk(BaseModel):
    """A chunk returned from retrieval, annotated with its source and score."""

    chunk: DocumentChunk
    source: str = Field(..., description="Retrieval source: dense, lexical, or hybrid")
    rank: int = Field(..., ge=1, description="Rank position within retrieval results")
    score: float = Field(..., description="Retrieval relevance score")

    @field_validator("source")
    @classmethod
    def _source_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("source must not be empty")
        return v.strip().lower()


class SourceReference(BaseModel):
    """A reference pointing back to the source chunk of a document."""

    document_id: UUID
    chunk_id: UUID
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)

    @field_validator("page_end")
    @classmethod
    def _page_end_gte_page_start(cls, v: int, info) -> int:
        if info.data.get("page_start") is not None and v < info.data["page_start"]:
            raise ValueError("page_end must be greater than or equal to page_start")
        return v


class RetrievalMetadata(BaseModel):
    """Optional metadata describing how a question was answered."""

    total_chunks_retrieved: int = Field(default=0, ge=0)
    dense_score: float | None = None
    lexical_score: float | None = None
    rerank_applied: bool = False


class QuestionAnswer(BaseModel):
    """An answer to a question, grounded in retrieved document chunks."""

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    document_id: UUID | None = None
    sources: list[SourceReference] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata | None = None

    @field_validator("question", "answer")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("field must not be empty or whitespace-only")
        return v.strip()


# Backward-compatible model registry: alias Any for optional extensibility.
ModelLike = Any
