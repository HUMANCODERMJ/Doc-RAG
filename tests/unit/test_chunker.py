"""Unit tests for text chunking (Milestone 2)."""

from uuid import UUID, uuid4

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import ChunkingError, EmptyDocumentError
from app.core.models import DocumentChunk, ExtractedPage
from app.ingestion.chunker import create_text_chunker

DOCUMENT_ID = uuid4()


def _sentence(index: int) -> str:
    """A short sentence-like unit with a capitalized start."""
    return f"This is sentence number {index} with several words here."


def _make_pages(page_texts: dict[int, str]) -> list[ExtractedPage]:
    return [
        ExtractedPage(document_id=DOCUMENT_ID, page_number=page, text=text)
        for page, text in sorted(page_texts.items())
    ]


@pytest.fixture
def _set_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a minimal valid environment for Settings."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


def test_small_document_one_chunk(_set_env: None) -> None:
    """A small document should produce a single chunk."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=800, chunk_overlap=120, min_chunk_size=100)
    )
    pages = _make_pages(
        {1: " ".join(_sentence(i) for i in range(15))}  # ~135 words
    )
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 1
    assert chunks[0].text.strip() != ""


def test_large_document_multiple_chunks(_set_env: None) -> None:
    """A large document should produce multiple chunks."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(20))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert len(chunks) > 1


def test_sequential_chunk_indexes(_set_env: None) -> None:
    """Chunk indexes should be sequential starting from 0."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(20))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_no_empty_chunks(_set_env: None) -> None:
    """No chunk should be empty or whitespace-only."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(20))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    for chunk in chunks:
        assert chunk.text.strip() != ""


def test_deterministic_chunk_ids(_set_env: None) -> None:
    """The same document with identical content should produce identical chunk IDs."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=20, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(30))})
    chunks1 = chunker.chunk(str(DOCUMENT_ID), pages)
    chunks2 = chunker.chunk(str(DOCUMENT_ID), pages)

    assert [c.chunk_id for c in chunks1] == [c.chunk_id for c in chunks2]


def test_chunk_ids_unique_within_document(_set_env: None) -> None:
    """Chunk IDs within the same document should be unique."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=10, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(40))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_single_page_chunk_page_mapping(_set_env: None) -> None:
    """A chunk within one page should have identical page_start and page_end."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=800, chunk_overlap=100, min_chunk_size=10)
    )
    pages = _make_pages({5: " ".join(_sentence(i) for i in range(10))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert len(chunks) == 1
    assert chunks[0].page_start == 5
    assert chunks[0].page_end == 5


def test_cross_page_chunk_page_mapping(_set_env: None) -> None:
    """A chunk spanning pages should have correct page_start and page_end."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=120, chunk_overlap=20, min_chunk_size=10)
    )
    pages = _make_pages(
        {
            3: " ".join(_sentence(i) for i in range(10)),
            4: " ".join(_sentence(i) for i in range(10, 20)),
        }
    )
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert len(chunks) > 0
    # Page 3 (10 sentences ~90 words) plus page 4 sentences exceeds chunk_size,
    # so the first chunk must span the page boundary.
    assert chunks[0].page_start == 3
    assert chunks[0].page_end == 4
    for chunk in chunks:
        assert chunk.page_start in (3, 4)
        assert chunk.page_end in (3, 4)
        assert chunk.page_start <= chunk.page_end


def test_empty_document_raises_empty_document_error(_set_env: None) -> None:
    """A document with no text should raise EmptyDocumentError."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=20, min_chunk_size=10)
    )
    pages = _make_pages({1: "", 2: ""})
    with pytest.raises(EmptyDocumentError):
        chunker.chunk(str(DOCUMENT_ID), pages)


def test_no_pages_raises_empty_document_error(_set_env: None) -> None:
    """No pages provided should raise EmptyDocumentError."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=20, min_chunk_size=10)
    )
    with pytest.raises(EmptyDocumentError):
        chunker.chunk(str(DOCUMENT_ID), [])


def test_invalid_document_id_raises_chunking_error(_set_env: None) -> None:
    """An invalid document_id should raise ChunkingError."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=20, min_chunk_size=10)
    )
    with pytest.raises(ChunkingError):
        chunker.chunk("not-a-valid-uuid", _make_pages({1: "text here"}))


def test_chunk_overlap_applied(_set_env: None) -> None:
    """Consecutive chunks should share overlapping words."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=120, chunk_overlap=20, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(60))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    if len(chunks) > 1:
        words_0 = set(chunks[0].text.split())
        words_1 = set(chunks[1].text.split())
        overlap = words_0 & words_1
        assert len(overlap) > 0, f"No overlap between chunks 0 and 1"


def test_approximate_token_count_populated(_set_env: None) -> None:
    """Each chunk should have approximate_token_count populated."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=100, chunk_overlap=20, min_chunk_size=10)
    )
    text = " ".join(_sentence(i) for i in range(10))
    pages = _make_pages({1: text})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    for chunk in chunks:
        assert chunk.approximate_token_count > 0
        expected = len(text.split())
        assert chunk.approximate_token_count <= expected + 5


def test_min_chunk_size_enforced(_set_env: None) -> None:
    """Chunks should meet the minimum chunk size."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=150, chunk_overlap=10, min_chunk_size=30)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(60))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert len(chunks) > 0
    for chunk in chunks[:-1] if len(chunks) > 1 else chunks:
        assert chunk.approximate_token_count >= 30


def test_chunk_settings_from_config(_set_env: None) -> None:
    """Chunker should use settings from configuration."""
    reset_settings()
    settings = Settings(chunk_size=200, chunk_overlap=40, min_chunk_size=50)
    chunker = create_text_chunker(settings=settings)

    text = " ".join(_sentence(i) for i in range(40))
    pages = _make_pages({1: text})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    for chunk in chunks:
        assert chunk.approximate_token_count <= 200 + 10  # allow small overage


def test_chunk_id_is_valid_uuid(_set_env: None) -> None:
    """Chunk IDs should be valid UUIDs."""
    reset_settings()
    chunker = create_text_chunker(
        Settings(chunk_size=1000, chunk_overlap=100, min_chunk_size=10)
    )
    pages = _make_pages({1: " ".join(_sentence(i) for i in range(10))})
    chunks = chunker.chunk(str(DOCUMENT_ID), pages)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert isinstance(chunk.chunk_id, UUID)
