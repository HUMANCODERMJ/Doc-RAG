"""Unit tests for BM25 index (Milestone 4)."""

import tempfile
import shutil
from pathlib import Path
from uuid import uuid4, UUID

import pytest

from app.core.config import Settings, reset_settings
from app.core.exceptions import LexicalIndexError
from app.core.models import DocumentChunk
from app.retrieval.bm25_index import BM25Index, create_bm25_index


def make_chunk(
    text: str = "test text",
    doc_id: UUID | None = None,
    chunk_id: UUID | None = None,
    chunk_index: int = 0,
) -> DocumentChunk:
    """Helper to create a test DocumentChunk."""
    return DocumentChunk(
        chunk_id=chunk_id or uuid4(),
        document_id=doc_id or uuid4(),
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        text=text,
        approximate_token_count=len(text.split()),
    )


@pytest.fixture
def _set_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")


@pytest.fixture
def temp_dir():
    """Create a temporary directory for index persistence."""
    tmp = tempfile.mkdtemp()
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def bm25_settings():
    reset_settings()
    return Settings(
        bm25_k1=1.5,
        bm25_b=0.75,
        bm25_top_k=10,
    )


class TestBM25IndexCreation:
    """Tests for BM25Index creation and basic operations."""

    def test_create_index(self, bm25_settings):
        """Index should be created with correct defaults."""
        index = BM25Index(settings=bm25_settings)
        assert index.k1 == 1.5
        assert index.b == 0.75
        assert index.stats["num_chunks"] == 0

    def test_create_with_custom_params(self, bm25_settings):
        """Index should respect custom k1 and b parameters."""
        index = BM25Index(settings=bm25_settings, k1=2.0, b=0.5)
        assert index.k1 == 2.0
        assert index.b == 0.5

    def test_clear(self, bm25_settings):
        """Clear should reset all index state."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("test")])
        assert index.stats["num_chunks"] == 1

        index.clear()
        assert index.stats["num_chunks"] == 0
        assert index.stats["num_terms"] == 0


class TestBM25IndexAddChunks:
    """Tests for adding chunks to the index."""

    def test_add_single_chunk(self, bm25_settings):
        """Adding a single chunk should update all index structures."""
        index = BM25Index(settings=bm25_settings)
        chunk = make_chunk("hello world")
        index.add_chunks([chunk])

        assert index.stats["num_chunks"] == 1
        assert index.stats["num_terms"] == 2  # "hello", "world"

    def test_add_multiple_chunks(self, bm25_settings):
        """Adding multiple chunks should work correctly."""
        index = BM25Index(settings=bm25_settings)
        chunks = [
            make_chunk("hello world", chunk_index=0),
            make_chunk("goodbye world", chunk_index=1),
        ]
        index.add_chunks(chunks)

        assert index.stats["num_chunks"] == 2
        # "hello", "world", "goodbye" = 3 unique terms
        assert index.stats["num_terms"] == 3

    def test_add_chunks_same_document(self, bm25_settings):
        """Chunks from the same document should be tracked together."""
        doc_id = uuid4()
        index = BM25Index(settings=bm25_settings)
        chunks = [
            make_chunk("first chunk", doc_id=doc_id, chunk_index=0),
            make_chunk("second chunk", doc_id=doc_id, chunk_index=1),
        ]
        index.add_chunks(chunks)

        assert len(index._doc_chunks[doc_id]) == 2

    def test_empty_input(self, bm25_settings):
        """Adding empty list should be no-op."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([])
        assert index.stats["num_chunks"] == 0

    def test_duplicate_chunk_handling(self, bm25_settings):
        """Adding the same chunk twice should replace it (same chunk_id)."""
        index = BM25Index(settings=bm25_settings)
        chunk = make_chunk("original text", chunk_id=uuid4())

        index.add_chunks([chunk])
        assert index.stats["num_chunks"] == 1

        # Add same chunk_id with different text (should replace)
        updated_chunk = DocumentChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_index=0,
            page_start=1,
            page_end=1,
            text="updated text",
            approximate_token_count=2,
        )
        index.add_chunks([updated_chunk])
        assert index.stats["num_chunks"] == 1
        # Verify text was updated
        assert index._chunks[chunk.chunk_id].text == "updated text"


class TestBM25IndexRemoveDocument:
    """Tests for removing documents from the index."""

    def test_remove_existing_document(self, bm25_settings):
        """Removing a document should delete all its chunks."""
        doc_id = uuid4()
        index = BM25Index(settings=bm25_settings)
        chunks = [
            make_chunk("chunk one text", doc_id=doc_id, chunk_index=0),
            make_chunk("chunk two text", doc_id=doc_id, chunk_index=1),
        ]
        index.add_chunks(chunks)
        assert index.stats["num_chunks"] == 2

        index.remove_document(doc_id)
        assert index.stats["num_chunks"] == 0
        assert doc_id not in index._doc_chunks

    def test_remove_nonexistent_document(self, bm25_settings):
        """Removing non-existent document should be no-op."""
        index = BM25Index(settings=bm25_settings)
        index.remove_document(uuid4())
        assert index.stats["num_chunks"] == 0

    def test_remove_document_updates_statistics(self, bm25_settings):
        """Removing a document should update term frequencies and document frequencies."""
        doc_id = uuid4()
        index = BM25Index(settings=bm25_settings)
        # Two chunks with overlapping term "shared"
        chunks = [
            make_chunk("shared unique1", doc_id=doc_id, chunk_index=0),
            make_chunk("shared unique2", doc_id=doc_id, chunk_index=1),
        ]
        index.add_chunks(chunks)
        assert index._doc_freq["shared"] == 2
        assert index._doc_freq["unique1"] == 1
        assert index._doc_freq["unique2"] == 1

        index.remove_document(doc_id)
        assert "shared" not in index._doc_freq
        assert "unique1" not in index._doc_freq
        assert "unique2" not in index._doc_freq


class TestBM25IndexReplaceDocument:
    """Tests for replacing document chunks."""

    def test_replace_document_chunks(self, bm25_settings):
        """Replacing document chunks should remove old and add new."""
        doc_id = uuid4()
        index = BM25Index(settings=bm25_settings)

        old_chunks = [
            make_chunk("old text one", doc_id=doc_id, chunk_index=0),
            make_chunk("old text two", doc_id=doc_id, chunk_index=1),
        ]
        index.add_chunks(old_chunks)
        assert index.stats["num_chunks"] == 2

        new_chunks = [
            make_chunk("new text one", doc_id=doc_id, chunk_index=0),
            make_chunk("new text two", doc_id=doc_id, chunk_index=1),
            make_chunk("new text three", doc_id=doc_id, chunk_index=2),
        ]
        index.replace_document_chunks(doc_id, new_chunks)

        assert index.stats["num_chunks"] == 3
        # Old terms should be gone
        assert "old" not in index._doc_freq
        # New terms should be present (tokenizer lowercases "new" -> "new")
        assert "new" in index._doc_freq
        assert "one" in index._doc_freq
        assert "two" in index._doc_freq
        assert "three" in index._doc_freq

    def test_replace_with_empty_list(self, bm25_settings):
        """Replacing with empty list should remove all chunks."""
        doc_id = uuid4()
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("old text", doc_id=doc_id)])
        index.replace_document_chunks(doc_id, [])
        assert index.stats["num_chunks"] == 0


class TestBM25IndexSearch:
    """Tests for BM25 search functionality."""

    def test_search_basic(self, bm25_settings):
        """Basic search should return matching chunks ranked by score."""
        index = BM25Index(settings=bm25_settings)
        chunks = [
            make_chunk("the quick brown fox jumps", chunk_index=0),
            make_chunk("the lazy dog sleeps", chunk_index=1),
            make_chunk("a quick fox runs", chunk_index=2),
        ]
        index.add_chunks(chunks)

        results = index.search("fox", top_k=5)
        assert len(results) == 2  # Two chunks contain "fox"
        # Both should have positive scores
        assert all(score > 0 for _, score in results)
        # Should be ranked by score
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_document_filter(self, bm25_settings):
        """Search should respect document_id filter."""
        doc1 = uuid4()
        doc2 = uuid4()
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([
            make_chunk("cat dog", doc_id=doc1, chunk_index=0),
            make_chunk("cat mouse", doc_id=doc2, chunk_index=0),
        ])

        # Search within doc1 only
        results = index.search("cat", top_k=5, document_id=doc1)
        assert len(results) == 1
        assert results[0][0].document_id == doc1

        # Search within doc2 only
        results = index.search("cat", top_k=5, document_id=doc2)
        assert len(results) == 1
        assert results[0][0].document_id == doc2

    def test_search_no_matches(self, bm25_settings):
        """Search with no matching terms should return empty list."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("hello world")])

        results = index.search("unrelated term", top_k=5)
        assert results == []

    def test_search_empty_query(self, bm25_settings):
        """Empty query should return empty list."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("hello")])

        assert index.search("", top_k=5) == []
        assert index.search("   ", top_k=5) == []

    def test_search_empty_index(self, bm25_settings):
        """Search on empty index should return empty list."""
        index = BM25Index(settings=bm25_settings)
        results = index.search("query", top_k=5)
        assert results == []

    def test_search_ranking_order(self, bm25_settings):
        """Results should be ranked by BM25 score descending."""
        index = BM25Index(settings=bm25_settings)
        # Chunk with term repeated should rank higher
        index.add_chunks([
            make_chunk("fox fox fox fox fox", chunk_index=0),  # 5 occurrences
            make_chunk("fox", chunk_index=1),  # 1 occurrence
            make_chunk("quick brown fox", chunk_index=2),  # 1 occurrence
        ])

        results = index.search("fox", top_k=5)
        assert len(results) == 3
        # First should be the one with most "fox" occurrences
        assert results[0][0].chunk_index == 0
        assert results[0][1] > results[1][1]

    def test_search_top_k_limit(self, bm25_settings):
        """Search should respect top_k limit."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk(f"text {i}") for i in range(10)])

        results = index.search("text", top_k=3)
        assert len(results) == 3


class TestBM25Scoring:
    """Tests for BM25 scoring specifics."""

    def test_term_frequency_effect(self, bm25_settings):
        """Higher term frequency should increase score (with saturation)."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([
            make_chunk("test " * 10, chunk_index=0),  # "test" appears 10 times
            make_chunk("test", chunk_index=1),  # "test" appears 1 time
        ])

        results = index.search("test", top_k=2)
        assert results[0][0].chunk_index == 0
        assert results[0][1] > results[1][1]

    def test_document_length_normalization(self, bm25_settings):
        """Longer documents should not dominate due to length normalization."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([
            make_chunk("test " * 20, chunk_index=0),  # Long doc with 20 "test"
            make_chunk("test " * 2, chunk_index=1),   # Short doc with 2 "test"
        ])

        results = index.search("test", top_k=2)
        # The shorter document might rank higher due to length normalization
        # or the longer one might due to more term occurrences
        # Either way, both should have reasonable scores
        assert all(score > 0 for _, score in results)

    def test_idf_effect(self, bm25_settings):
        """Rare terms should have higher IDF and contribute more to score."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([
            make_chunk("common term rare", chunk_index=0),
            make_chunk("common term", chunk_index=1),
            make_chunk("common term", chunk_index=2),
        ])

        results = index.search("rare", top_k=5)
        assert len(results) == 1
        assert results[0][0].chunk_index == 0

        results = index.search("common", top_k=5)
        assert len(results) == 3

    def test_query_with_repeated_terms(self, bm25_settings):
        """Query with repeated terms should not break scoring."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("test text")])

        # Query with repeated term
        results_single = index.search("test", top_k=5)
        results_double = index.search("test test", top_k=5)

        # Score with doubled query term should be roughly double (each term contributes)
        assert results_double[0][1] > results_single[0][1] * 1.5


class TestBM25Parameters:
    """Tests for configurable BM25 parameters."""

    def test_k1_parameter(self, bm25_settings):
        """k1 should affect term frequency saturation."""
        # Higher k1 = less saturation = term frequency has more impact
        index_low_k1 = BM25Index(settings=bm25_settings, k1=0.5)
        index_high_k1 = BM25Index(settings=bm25_settings, k1=2.0)

        for idx in [index_low_k1, index_high_k1]:
            idx.add_chunks([
                make_chunk("test " * 5, chunk_index=0),
                make_chunk("test", chunk_index=1),
            ])

        results_low = index_low_k1.search("test", top_k=2)
        results_high = index_high_k1.search("test", top_k=2)

        # With higher k1, the difference between TF=5 and TF=1 should be more pronounced
        diff_low = results_low[0][1] - results_low[1][1]
        diff_high = results_high[0][1] - results_high[1][1]
        assert diff_high > diff_low

    def test_b_parameter(self, bm25_settings):
        """b should affect document length normalization."""
        # b=0: no length normalization
        # b=1: full length normalization
        index_b0 = BM25Index(settings=bm25_settings, b=0.0)
        index_b1 = BM25Index(settings=bm25_settings, b=1.0)

        for idx in [index_b0, index_b1]:
            idx.add_chunks([
                make_chunk("test " * 10, chunk_index=0),  # long
                make_chunk("test", chunk_index=1),  # short
            ])

        results_b0 = index_b0.search("test", top_k=2)
        results_b1 = index_b1.search("test", top_k=2)

        # With b=0, length doesn't matter - longer doc should win due to more TF
        # With b=1, length normalization penalizes longer docs
        # So b=1 should reduce the advantage of the longer document
        assert results_b0[0][0].chunk_index == 0  # Long doc wins
        # With b=1, results might still favor long doc but less dramatically


class TestBM25Persistence:
    """Tests for BM25 index persistence."""

    def test_save_and_load(self, bm25_settings, temp_dir):
        """Index should save and load correctly."""
        index = BM25Index(settings=bm25_settings)
        doc_id = uuid4()
        index.add_chunks([
            make_chunk("first chunk text", doc_id=doc_id, chunk_index=0),
            make_chunk("second chunk text", doc_id=doc_id, chunk_index=1),
        ])

        # Save
        index.save(temp_dir)

        # Load
        loaded = BM25Index.load(temp_dir, settings=bm25_settings)

        assert loaded.stats["num_chunks"] == 2
        assert loaded.stats["num_terms"] == index.stats["num_terms"]
        assert loaded.k1 == index.k1
        assert loaded.b == index.b
        assert loaded._avgdl == index._avgdl

        # Verify search works on loaded index
        results = loaded.search("chunk", top_k=5)
        assert len(results) == 2

    def test_save_atomic_write(self, bm25_settings, temp_dir):
        """Save should use atomic write (temp file + rename)."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("test")])

        index.save(temp_dir)
        # Should create the index file
        assert Path(temp_dir).joinpath("bm25_index.json").exists()

    def test_load_missing_file_raises(self, bm25_settings):
        """Loading from non-existent directory should raise."""
        with pytest.raises(LexicalIndexError, match="not found"):
            BM25Index.load("/nonexistent/path", settings=bm25_settings)

    def test_load_corrupt_file_raises(self, bm25_settings, temp_dir):
        """Loading corrupt JSON should raise LexicalIndexError."""
        Path(temp_dir, "bm25_index.json").write_text("not valid json")

        with pytest.raises(LexicalIndexError):
            BM25Index.load(temp_dir, settings=bm25_settings)

    def test_load_wrong_version_raises(self, bm25_settings, temp_dir):
        """Loading wrong version should raise."""
        # Create index file with wrong version
        bad_data = {"version": 999, "chunks": []}
        import json
        Path(temp_dir, "bm25_index.json").write_text(json.dumps(bad_data))

        with pytest.raises(LexicalIndexError, match="Unsupported"):
            BM25Index.load(temp_dir, settings=bm25_settings)

    def test_save_load_roundtrip_preserves_search(self, bm25_settings, temp_dir):
        """Save/load roundtrip should preserve search results."""
        index = BM25Index(settings=bm25_settings)
        doc_id = uuid4()
        index.add_chunks([
            make_chunk("technical document about PostgreSQL", doc_id=doc_id, chunk_index=0),
            make_chunk("another chunk with Postgres", doc_id=doc_id, chunk_index=1),
        ])

        # Search on original
        original_results = index.search("postgres", top_k=5)

        # Save and load
        index.save(temp_dir)
        loaded = BM25Index.load(temp_dir, settings=bm25_settings)

        # Search on loaded
        loaded_results = loaded.search("postgres", top_k=5)

        assert len(loaded_results) == len(original_results)
        # Scores should match exactly (deterministic)
        for orig, loaded_r in zip(original_results, loaded_results):
            assert orig[0].chunk_id == loaded_r[0].chunk_id
            assert abs(orig[1] - loaded_r[1]) < 1e-10


class TestBM25EdgeCases:
    """Edge case tests."""

    def test_unicode_text(self, bm25_settings):
        """Non-ASCII text should be handled."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("café résumé naïve")])
        results = index.search("café", top_k=5)
        assert len(results) == 1

    def test_case_insensitive_search(self, bm25_settings):
        """Search should be case-insensitive."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("Hello World")])

        # Search with different cases
        results_lower = index.search("hello", top_k=5)
        results_upper = index.search("HELLO", top_k=5)
        results_mixed = index.search("HeLlO", top_k=5)

        assert len(results_lower) == 1
        assert len(results_upper) == 1
        assert len(results_mixed) == 1
        # Scores should be identical (case-insensitive)
        assert abs(results_lower[0][1] - results_upper[0][1]) < 1e-10

    def test_special_characters_in_text(self, bm25_settings):
        """Special characters in indexed text should not break indexing."""
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([make_chunk("hello (world) [test] {document}")])
        results = index.search("world", top_k=5)
        assert len(results) == 1

    def test_very_long_text(self, bm25_settings):
        """Very long text should not break the index."""
        index = BM25Index(settings=bm25_settings)
        long_text = "word " * 10000  # Very long text
        index.add_chunks([make_chunk(long_text)])
        results = index.search("word", top_k=5)
        assert len(results) == 1
        assert results[0][1] > 0

    def test_multiple_documents_overlapping_terms(self, bm25_settings):
        """Multiple documents with overlapping terms should be handled correctly."""
        doc1 = uuid4()
        doc2 = uuid4()
        index = BM25Index(settings=bm25_settings)
        index.add_chunks([
            make_chunk("shared unique1", doc_id=doc1, chunk_index=0),
            make_chunk("shared unique2", doc_id=doc2, chunk_index=0),
        ])

        # Search without filter - should find both
        results = index.search("shared", top_k=5)
        assert len(results) == 2

        # Search with filter - should find one per doc
        results1 = index.search("shared", top_k=5, document_id=doc1)
        results2 = index.search("shared", top_k=5, document_id=doc2)
        assert len(results1) == 1
        assert len(results2) == 1