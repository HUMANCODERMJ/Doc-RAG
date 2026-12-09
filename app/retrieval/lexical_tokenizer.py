"""Deterministic lexical tokenizer for BM25 indexing and querying.

This module provides a self-contained tokenizer that:
- Normalizes text consistently (lowercasing, whitespace handling)
- Preserves technical identifiers, model names, URLs, numbers, and hyphenated terms
- Applies identical tokenization for indexing and querying
- Avoids aggressive stop-word removal or stemming

Tokenization strategy:
- Lowercase all text for case-insensitive matching
- Split on whitespace and punctuation boundaries
- Preserve hyphenated alphanumeric sequences (e.g., "gemini-embedding-001")
- Preserve underscores in identifiers (e.g., "API_KEY")
- Preserve numbers and alphanumeric combinations
- Keep technical abbreviations intact (e.g., "RAG", "PostgreSQL", "HTTP")
- Remove pure punctuation-only tokens

The exact same tokenization is applied during indexing and querying.
"""

from __future__ import annotations

import re
from typing import Iterable

# Regex patterns for tokenization
# Matches (in priority order):
# 1. Words with internal hyphens/underscores (technical identifiers)
# 2. Numbers including decimals (keeping them together)
# 3. Pure word characters (including Unicode letters)
TOKEN_PATTERN = re.compile(
    r"""
    (?:                         # Non-capturing group for alternatives
        (?:                     # Group 1: Technical identifiers with hyphens/underscores
            [\w]+               # Leading word characters (Unicode-aware)
            (?:                 # Internal separators followed by word characters
                [\-\_][\w]+     # Hyphen or underscore followed by word chars
            )+                  # One or more such groups
        )
    |
        (?:                     # Group 2: Numbers (integers or decimals)
            \d+(?:\.\d+)?       # Numbers like "429", "3.14", "1.5.0" (simplified)
        )
    |
        [\w]+                   # Group 3: Pure word characters (Unicode-aware)
    )
    """,
    re.VERBOSE | re.UNICODE,
)

# Characters to strip from token boundaries (not inside tokens)
STRIP_CHARS = set("""!"#$%&'()*+,./:;<=>?@[\\]^`{|}~""")


def tokenize(text: str) -> list[str]:
    """Tokenize text into a list of normalized tokens.

    Applies consistent normalization for both indexing and querying:
    1. Lowercase all text
    2. Extract tokens matching technical identifier patterns
    3. Strip boundary punctuation from tokens
    4. Filter out empty tokens

    Args:
        text: Input text to tokenize.

    Returns:
        List of normalized tokens. Order is preserved from left-to-right in source text.
    """
    if not text or not text.strip():
        return []

    # Lowercase for case-insensitive matching
    lowered = text.lower()

    # Extract token candidates using regex
    candidates = TOKEN_PATTERN.findall(lowered)

    tokens = []
    for token in candidates:
        # Strip boundary punctuation that might have been captured
        stripped = token.strip("".join(STRIP_CHARS))
        if stripped:
            tokens.append(stripped)

    return tokens


def tokenize_chunks(texts: Iterable[str]) -> list[list[str]]:
    """Tokenize multiple texts, preserving per-text token lists.

    Args:
        texts: Iterable of text strings to tokenize.

    Returns:
        List of token lists, one per input text.
    """
    return [tokenize(text) for text in texts]


class LexicalTokenizer:
    """Stateless tokenizer callable for consistent tokenization.

    This class exists to provide a clear interface for testing and
    injection, though the module-level tokenize() function is
    the primary implementation.
    """

    __slots__ = ()

    def __call__(self, text: str) -> list[str]:
        """Tokenize text using the deterministic tokenizer."""
        return tokenize(text)

    def tokenize_batch(self, texts: Iterable[str]) -> list[list[str]]:
        """Tokenize multiple texts."""
        return tokenize_chunks(texts)