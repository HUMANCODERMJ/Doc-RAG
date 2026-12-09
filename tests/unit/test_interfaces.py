"""Unit tests for component interface (Protocol) signature consistency."""

import inspect
import pytest
from typing import Protocol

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


def _protocol_methods(proto: type[Protocol]) -> dict[str, inspect.Signature]:
    """Return public method name -> signature for a Protocol."""
    return {
        name: inspect.signature(method)
        for name, method in vars(proto).items()
        if not name.startswith("_")
        and inspect.isfunction(method)
    }


def test_pdf_extractor_interface() -> None:
    """PDFExtractor should expose extract(file_path) -> list[ExtractedPage]."""
    methods = _protocol_methods(PDFExtractor)
    assert "extract" in methods
    sig = methods["extract"]
    params = list(sig.parameters.keys())
    assert params == ["self", "file_path"]
    assert sig.return_annotation is not inspect.Parameter.empty


def test_text_cleaner_interface() -> None:
    """TextCleaner should expose clean(text) -> str."""
    methods = _protocol_methods(TextCleaner)
    assert "clean" in methods
    sig = methods["clean"]
    params = list(sig.parameters.keys())
    assert params == ["self", "text"]


def test_text_chunker_interface() -> None:
    """TextChunker should expose chunk(document_id, pages) -> list[DocumentChunk]."""
    methods = _protocol_methods(TextChunker)
    assert "chunk" in methods
    sig = methods["chunk"]
    params = list(sig.parameters.keys())
    assert params == ["self", "document_id", "pages"]


def test_embedding_provider_interface() -> None:
    """EmbeddingProvider should expose embed_text(text) and embed_batch(texts)."""
    methods = _protocol_methods(EmbeddingProvider)
    assert set(methods.keys()) == {"embed_text", "embed_batch"}
    assert list(methods["embed_text"].parameters.keys()) == ["self", "text"]
    assert list(methods["embed_batch"].parameters.keys()) == ["self", "texts"]


def test_vector_store_interface() -> None:
    """VectorStore should expose add_chunks, search, delete_document, validate_configuration."""
    methods = _protocol_methods(VectorStore)
    assert set(methods.keys()) == {
        "add_chunks",
        "search",
        "delete_document",
        "validate_configuration",
    }
    assert list(methods["add_chunks"].parameters.keys()) == [
        "self",
        "document_id",
        "chunks",
        "embeddings",
    ]
    assert list(methods["search"].parameters.keys()) == ["self", "query_embedding", "top_k"]
    assert list(methods["validate_configuration"].parameters.keys()) == ["self", "settings"]


def test_document_repository_interface() -> None:
    """DocumentRepository should expose save, get, list_all, update_status."""
    methods = _protocol_methods(DocumentRepository)
    assert set(methods.keys()) == {
        "save",
        "get",
        "list_all",
        "update_status",
    }


def test_chunk_repository_interface() -> None:
    """ChunkRepository should expose save, get_by_document, delete_by_document."""
    methods = _protocol_methods(ChunkRepository)
    assert set(methods.keys()) == {
        "save",
        "get_by_document",
        "delete_by_document",
    }


def test_lexical_search_provider_interface() -> None:
    """LexicalSearchProvider should expose add_chunks, search, remove_document."""
    methods = _protocol_methods(LexicalSearchProvider)
    assert set(methods.keys()) == {
        "add_chunks",
        "search",
        "remove_document",
    }


def test_llm_provider_interface() -> None:
    """LLMProvider should expose generate_answer(question, context_chunks) and generate_summary(text)."""
    methods = _protocol_methods(LLMProvider)
    assert set(methods.keys()) == {"generate_answer", "generate_summary"}
    assert list(methods["generate_answer"].parameters.keys()) == [
        "self",
        "question",
        "context_chunks",
    ]
    assert list(methods["generate_summary"].parameters.keys()) == ["self", "text"]
