"""Centralized application configuration using Pydantic Settings.

Configuration values are loaded from environment variables and `.env` files.
Non-secret settings have sensible defaults; secrets (API keys) must be supplied
via environment variables and are never hardcoded.
"""

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    # --- Gemini API ---
    gemini_api_key: str = Field(..., description="Google Gemini API key")

    # --- Model identifiers ---
    gemini_model_name: str = Field(
        default="gemini-1.5-pro", description="Generation model identifier"
    )
    embedding_model_name: str = Field(
        default="gemini-embedding-001", description="Embedding model identifier"
    )
    embedding_dimensions: int = Field(
        default=768, ge=1, description="Embedding vector dimension"
    )
    embedding_task_type: str = Field(
        default="RETRIEVAL_DOCUMENT", description="Task type for document embeddings"
    )
    embedding_query_task_type: str = Field(
        default="RETRIEVAL_QUERY", description="Task type for query embeddings"
    )

    # --- Vector store ---
    chroma_persist_directory: str = Field(
        default="data/chroma", description="ChromaDB persistence directory"
    )
    chroma_collection_name: str = Field(
        default="document_embeddings", description="ChromaDB collection name"
    )
    chroma_distance_metric: str = Field(
        default="cosine", description="ChromaDB distance metric: cosine, l2, or ip"
    )
    faiss_persist_directory: str | None = Field(
        default=None, description="Optional FAISS persistence directory"
    )

    # --- Lexical index ---
    lexical_persist_directory: str = Field(
        default="data/lexical", description="BM25 lexical index persistence directory"
    )

    # --- Ingestion ---
    pdf_upload_directory: str = Field(
        default="data/uploads", description="Directory for uploaded PDFs"
    )
    max_upload_size_mb: int = Field(
        default=10, ge=1, description="Maximum upload file size in megabytes"
    )

    # --- Chunking ---
    chunk_size: int = Field(
        default=800, ge=100, description="Target chunk size in approximate tokens"
    )
    chunk_overlap: int = Field(
        default=120, ge=0, description="Overlap between adjacent chunks in approximate tokens"
    )
    min_chunk_size: int = Field(
        default=100, ge=1, description="Minimum valid chunk size in approximate tokens"
    )

    # --- Retrieval ---
    dense_top_k: int = Field(
        default=10, ge=1, description="Number of candidates from dense retrieval"
    )
    bm25_top_k: int = Field(default=10, ge=1, description="Number of candidates from BM25 search")
    bm25_k1: float = Field(
        default=1.5, ge=0.0, description="BM25 k1 parameter (term frequency saturation)"
    )
    bm25_b: float = Field(
        default=0.75, ge=0.0, le=1.0, description="BM25 b parameter (document length normalization)"
    )
    # Hybrid retrieval settings
    dense_retrieval_top_k: int = Field(
        default=10, ge=1, description="Number of candidates from dense retrieval for hybrid search"
    )
    lexical_retrieval_top_k: int = Field(
        default=10, ge=1, description="Number of candidates from lexical retrieval for hybrid search"
    )
    final_top_k: int = Field(
        default=5, ge=1, description="Final number of chunks after RRF fusion and ranking"
    )
    rrf_constant: int = Field(
        default=60, ge=1, description="Reciprocal Rank Fusion constant k"
    )
    embedding_batch_size: int = Field(
        default=32, ge=1, le=100, description="Batch size for embedding API calls"
    )

    # --- Context Building ---
    context_token_budget: int = Field(
        default=4000, ge=100, description="Maximum approximate token budget for context"
    )

    # --- Generation ---
    gemini_generation_model: str = Field(
        default="gemini-1.5-flash", description="Generation model identifier"
    )
    max_output_tokens: int = Field(
        default=1000, ge=1, description="Maximum tokens in generation output"
    )
    temperature: float = Field(
        default=0.3, ge=0.0, le=2.0, description="Sampling temperature for generation"
    )
    generation_timeout_seconds: float = Field(
        default=30.0, ge=1.0, le=120.0, description="Timeout for generation API calls in seconds"
    )

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_overlap_less_than_chunk_size(cls, v: int, info) -> int:
        """Chunk overlap must be smaller than chunk size."""
        if info.data.get("chunk_size") is not None and v >= info.data["chunk_size"]:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v

    @field_validator("chroma_distance_metric")
    @classmethod
    def _validate_distance_metric(cls, v: str) -> str:
        """ChromaDB distance metric must be one of the supported values."""
        allowed = {"cosine", "l2", "ip"}
        if v not in allowed:
            raise ValueError(f"chroma_distance_metric must be one of {allowed}")
        return v

    @field_validator("embedding_task_type", "embedding_query_task_type")
    @classmethod
    def _validate_task_type(cls, v: str) -> str:
        """Task type must be a recognized Gemini embedding task type."""
        allowed = {
            "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY",
            "SEMANTIC_SIMILARITY",
            "CLASSIFICATION",
            "CLUSTERING",
        }
        if v not in allowed:
            raise ValueError(f"embedding task type must be one of {allowed}")
        return v

    @field_validator("gemini_generation_model")
    @classmethod
    def _validate_generation_model(cls, v: str) -> str:
        """Generation model must be a recognized Gemini generation model."""
        allowed = {
            "gemini-1.5-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash-8b",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
        }
        if v not in allowed:
            raise ValueError(f"generation model must be one of {allowed}")
        return v

    @field_validator("rrf_constant")
    @classmethod
    def _validate_rrf_constant(cls, v: int) -> int:
        """RRF constant must be positive."""
        if v < 1:
            raise ValueError("rrf_constant must be >= 1")
        return v

    @field_validator("dense_retrieval_top_k", "lexical_retrieval_top_k")
    @classmethod
    def _validate_hybrid_top_k(cls, v: int) -> int:
        """Hybrid retrieval top-k values must be positive."""
        if v < 1:
            raise ValueError("hybrid retrieval top-k must be >= 1")
        return v

    @field_validator("context_token_budget")
    @classmethod
    def _validate_context_budget(cls, v: int) -> int:
        """Context token budget must be reasonable."""
        if v < 100:
            raise ValueError("context_token_budget must be >= 100")
        return v

    @model_validator(mode="after")
    def _validate_final_top_k(self) -> "Settings":
        """final_top_k must not exceed the maximum retrieval candidate count."""
        max_candidates = max(self.dense_retrieval_top_k, self.lexical_retrieval_top_k)
        if self.final_top_k > max_candidates:
            raise ValueError(
                f"final_top_k ({self.final_top_k}) must not exceed "
                f"max(dense_retrieval_top_k, lexical_retrieval_top_k) ({max_candidates})"
            )
        return self

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "env_prefix": "",
        "case_sensitive": False,
        "extra": "ignore",
    }


# Lazy-initialized settings instance; accessed via `get_settings()`.
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return a cached Settings instance, initializing on first access."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset the cached settings instance (primarily for testing)."""
    global _settings
    _settings = None