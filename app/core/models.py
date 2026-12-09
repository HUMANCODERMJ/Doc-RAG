"""Typed, validated domain models for the document RAG system.

All models are Pydantic BaseModel subclasses. They are intentionally free of
infrastructure dependencies (Streamlit, ChromaDB, Gemini, etc.) so they can be
used by both domain services and future infrastructure layers.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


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


class HybridChunkResult(BaseModel):
    """A single chunk result from hybrid retrieval with RRF fusion metadata."""

    chunk: DocumentChunk
    dense_rank: int | None = Field(default=None, description="Rank from dense retrieval (1-based)")
    lexical_rank: int | None = Field(default=None, description="Rank from lexical retrieval (1-based)")
    dense_score: float | None = Field(default=None, description="Original dense retrieval score")
    lexical_score: float | None = Field(default=None, description="Original lexical retrieval score")
    rrf_dense_contribution: float = Field(default=0.0, description="RRF contribution from dense retrieval")
    rrf_lexical_contribution: float = Field(default=0.0, description="RRF contribution from lexical retrieval")
    rrf_score: float = Field(..., description="Final RRF fused score")
    final_rank: int = Field(..., ge=1, description="Final rank after RRF fusion")

    @model_validator(mode="after")
    def _validate_at_least_one_rank(self) -> "HybridChunkResult":
        """At least one retrieval source must have ranked this chunk."""
        if self.dense_rank is None and self.lexical_rank is None:
            raise ValueError("chunk must have at least a dense_rank or lexical_rank")
        return self


class HybridSearchResult(BaseModel):
    """Complete result of a hybrid search operation."""

    query: str
    chunks: list[HybridChunkResult] = Field(default_factory=list)
    document_id: UUID | None = None
    total_candidates: int = Field(default=0, ge=0)
    rrf_constant: int = Field(default=60, ge=1)

    @field_validator("chunks")
    @classmethod
    def _validate_unique_chunk_ids(cls, v: list[HybridChunkResult]) -> list[HybridChunkResult]:
        """Ensure no duplicate chunk IDs in results."""
        seen = set()
        for chunk in v:
            if chunk.chunk.chunk_id in seen:
                raise ValueError(f"duplicate chunk_id in hybrid results: {chunk.chunk.chunk_id}")
            seen.add(chunk.chunk.chunk_id)
        return v


class ContextChunk(BaseModel):
    """A chunk selected for LLM context with provenance."""

    chunk: DocumentChunk
    hybrid_rank: int = Field(..., ge=1, description="Original hybrid search rank")
    rrf_score: float = Field(..., description="RRF score from hybrid search")
    approximate_token_count: int = Field(..., ge=0, description="Approximate token count")

    @model_validator(mode="after")
    def _sync_approximate_token_count(self) -> "ContextChunk":
        """Ensure approximate_token_count matches the chunk's value."""
        self.approximate_token_count = self.chunk.approximate_token_count
        return self


class ContextBuilderResult(BaseModel):
    """Result of context building for LLM generation."""

    query: str
    chunks: list[ContextChunk] = Field(default_factory=list)
    total_approximate_tokens: int = Field(default=0, ge=0)
    token_budget: int = Field(..., ge=0)
    budget_exceeded: bool = False
    chunks_skipped: int = 0

    @model_validator(mode="after")
    def _compute_totals(self) -> "ContextBuilderResult":
        self.total_approximate_tokens = sum(c.approximate_token_count for c in self.chunks)
        self.budget_exceeded = self.total_approximate_tokens > self.token_budget
        return self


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
