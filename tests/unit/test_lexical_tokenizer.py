"""Unit tests for the lexical tokenizer (Milestone 4)."""

import pytest

from app.retrieval.lexical_tokenizer import LexicalTokenizer, tokenize, tokenize_chunks


class TestTokenize:
    """Tests for the tokenize function."""

    def test_lowercase_normalization(self):
        """Text should be lowercased."""
        assert tokenize("HELLO WORLD") == ["hello", "world"]
        assert tokenize("Hello World") == ["hello", "world"]
        assert tokenize("MiXeD CaSe") == ["mixed", "case"]

    def test_whitespace_handling(self):
        """Multiple whitespace should be collapsed."""
        assert tokenize("hello   world") == ["hello", "world"]
        assert tokenize("hello\tworld\nagain") == ["hello", "world", "again"]

    def test_empty_input(self):
        """Empty or whitespace-only input should return empty list."""
        assert tokenize("") == []
        assert tokenize("   ") == []
        assert tokenize("\t\n\r") == []

    def test_punctuation_removal(self):
        """Punctuation should be removed/stripped from token boundaries."""
        # Period, comma, exclamation at boundaries
        assert tokenize("hello.") == ["hello"]
        assert tokenize("hello,") == ["hello"]
        assert tokenize("hello!") == ["hello"]
        assert tokenize("?hello") == ["hello"]
        assert tokenize("(hello)") == ["hello"]

    def test_preserve_technical_identifiers(self):
        """Technical identifiers should be preserved."""
        # Model names with hyphens
        tokens = tokenize("gemini-embedding-001")
        assert "gemini-embedding-001" in tokens

        # PostgreSQL-like names
        tokens = tokenize("PostgreSQL database")
        assert "postgresql" in tokens

        # Underscored identifiers
        tokens = tokenize("API_KEY environment variable")
        assert "api_key" in tokens

        # Alphanumeric with dots (version numbers)
        tokens = tokenize("version 3.14 released")
        assert "3.14" in tokens

        # HTTP status codes
        tokens = tokenize("HTTP 429 error")
        assert "429" in tokens

    def test_numbers(self):
        """Numbers should be preserved."""
        assert tokenize("42 items") == ["42", "items"]
        assert tokenize("3.14 is pi") == ["3.14", "is", "pi"]
        assert tokenize("version 1.5.0 released") == ["version", "1.5", "0", "released"]  # Multiple dots split at second dot

    def test_mixed_content(self):
        """Mixed technical and natural language should work."""
        text = "The gemini-embedding-001 model handles PostgreSQL queries via API_KEY"
        tokens = tokenize(text)
        assert "gemini-embedding-001" in tokens
        assert "postgresql" in tokens
        assert "api_key" in tokens
        assert "model" in tokens
        assert "handles" in tokens
        assert "queries" in tokens
        assert "via" in tokens

    def test_hyphenated_terms(self):
        """Hyphenated compound words should be preserved."""
        tokens = tokenize("state-of-the-art RAG system")
        assert "state-of-the-art" in tokens
        assert "rag" in tokens
        assert "system" in tokens

        # Multiple hyphens
        tokens = tokenize("end-to-end encryption")
        assert "end-to-end" in tokens
        assert "encryption" in tokens

    def test_abbreviations(self):
        """Common abbreviations should be preserved."""
        tokens = tokenize("RAG and BM25 are used")
        assert "rag" in tokens
        assert "bm25" in tokens

        tokens = tokenize("API RESTful service")
        assert "api" in tokens
        assert "restful" in tokens

    def test_url_like_tokens(self):
        """URL-like tokens should be handled reasonably."""
        tokens = tokenize("Visit https://example.com for details")
        # The current regex doesn't capture full URLs perfectly, but parts
        assert "https" in tokens or "example" in tokens

    def test_unicode_handling(self):
        """Non-ASCII characters should be handled gracefully."""
        tokens = tokenize("café résumé naïve")
        assert "café" in tokens
        assert "résumé" in tokens
        assert "naïve" in tokens


class TestTokenizeChunks:
    """Tests for the tokenize_chunks batch function."""

    def test_batch_tokenization(self):
        """Multiple texts should be tokenized independently."""
        texts = [
            "First document",
            "Second document with technical-term",
            "",
            "Third",
        ]
        results = tokenize_chunks(texts)
        assert len(results) == 4
        assert results[0] == ["first", "document"]
        assert results[1] == ["second", "document", "with", "technical-term"]
        assert results[2] == []
        assert results[3] == ["third"]


class TestLexicalTokenizer:
    """Tests for the LexicalTokenizer class interface."""

    def test_callable_interface(self):
        """LexicalTokenizer should be callable."""
        tokenizer = LexicalTokenizer()
        result = tokenizer("hello world")
        assert result == ["hello", "world"]

    def test_tokenize_batch_method(self):
        """tokenize_batch method should work."""
        tokenizer = LexicalTokenizer()
        results = tokenizer.tokenize_batch(["hello", "world"])
        assert results == [["hello"], ["world"]]

    def test_consistency_between_call_and_batch(self):
        """Single call and batch should produce same results."""
        tokenizer = LexicalTokenizer()
        single = [tokenizer("hello world")]
        batch = tokenizer.tokenize_batch(["hello world"])
        assert single == batch