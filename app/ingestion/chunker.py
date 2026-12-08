"""Page-aware text chunking for extracted PDF pages.

Implements the :class:`app.core.interfaces.TextChunker` protocol by splitting
cleaned page text into overlapping :class:`app.core.models.DocumentChunk`
models while preserving page provenance.

Chunking is driven by the centralized :class:`app.core.config.Settings`
(chunk_size, chunk_overlap, min_chunk_size) expressed as approximate token
counts using a word-based approximation. Chunk IDs are deterministic: the same
document with identical content and configuration always produces the same
chunk IDs.
"""

from __future__ import annotations

import re
from typing import Sequence
from uuid import UUID, uuid5

from app.core.config import Settings, get_settings
from app.core.exceptions import ChunkingError, EmptyDocumentError
from app.core.interfaces import TextChunker
from app.core.models import DocumentChunk, ExtractedPage

# Deterministic UUID5 namespace for chunk IDs.
_CHUNK_ID_NAMESPACE = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _approximate_token_count(text: str) -> int:
    """Approximate token count using a word-based heuristic.

    Splits on whitespace and counts the resulting tokens. This is an
    approximation only — it does not match any specific tokenizer (e.g.
    Gemini's tokenizer) and should not be treated as an exact token count.
    """
    if not text or not text.strip():
        return 0
    return len(text.split())


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentence-like units for intelligent chunk boundaries.

    Splits on sentence-ending punctuation (``.`` ``!`` ``?``) followed by
    whitespace and a capital letter or digit, while preserving the delimiter
    with the preceding sentence. Falls back to splitting on newlines and then
    whitespace if no sentence boundaries are found.
    """
    if not text.strip():
        return []

    # Protect common abbreviations and decimals from being split.
    protected = text
    protected = re.sub(r"\b(e\.g\.)\b", "<EG>", protected)
    protected = re.sub(r"\b(i\.e\.)\b", "<IE>", protected)
    protected = re.sub(r"\b(etc\.)\b", "<ETC>", protected)
    protected = re.sub(r"\b(mr\.)\b", "<MR>", protected)
    protected = re.sub(r"\b(mrs\.)\b", "<MRS>", protected)
    protected = re.sub(r"\b(dr\.)\b", "<DR>", protected)
    protected = re.sub(r"\b(\d)\.(\d)\b", r"\1<DOT>\2", protected)

    # Split on sentence-ending punctuation followed by whitespace.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\(])", protected)

    sentences: list[str] = []
    for part in parts:
        part = part.replace("<EG>", "e.g.").replace("<IE>", "i.e.")
        part = part.replace("<ETC>", "etc.").replace("<MR>", "Mr.")
        part = part.replace("<MRS>", "Mrs.").replace("<DR>", "Dr.")
        part = part.replace("<DOT>", ".")
        part = part.strip()
        if part:
            sentences.append(part)

    if not sentences:
        # Fall back to line-based splitting.
        for line in text.split("\n"):
            line = line.strip()
            if line:
                sentences.append(line)

    return sentences


class _TextChunkerImpl(TextChunker):
    """Concrete, page-aware text chunker."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

        if self._settings.chunk_overlap >= self._settings.chunk_size:
            raise ChunkingError(
                "chunk_overlap must be less than chunk_size"
            )
        if self._settings.min_chunk_size > self._settings.chunk_size:
            raise ChunkingError(
                "min_chunk_size must not exceed chunk_size"
            )

    def chunk(
        self, document_id: str, pages: Sequence[ExtractedPage]
    ) -> list[DocumentChunk]:
        """Split cleaned page text into overlapping document chunks.

        Args:
            document_id: Identifier of the source document.
            pages: Ordered list of cleaned :class:`ExtractedPage` models.

        Returns:
            A list of :class:`DocumentChunk` models with sequential
            ``chunk_index`` values, accurate ``page_start`` / ``page_end``
            references, deterministic ``chunk_id`` values, and populated
            ``approximate_token_count`` fields.

        Raises:
            ChunkingError: If configuration is invalid or chunking fails.
            EmptyDocumentError: If no pages contain extractable text.
        """
        try:
            doc_uuid = UUID(document_id) if isinstance(document_id, str) else document_id
        except (ValueError, AttributeError) as exc:
            raise ChunkingError(f"Invalid document_id: {document_id}") from exc

        if not pages:
            raise EmptyDocumentError(
                f"No pages provided for chunking document {document_id}"
            )

        # Collect all sentences with their page provenance.
        sentence_units: list[tuple[int, str]] = []  # (page_number, sentence)
        for page in pages:
            if not page.text or not page.text.strip():
                continue  # preserve empty pages by skipping them for chunking
            sentences = _split_into_sentences(page.text)
            for sentence in sentences:
                sentence_units.append((page.page_number, sentence))

        if not sentence_units:
            raise EmptyDocumentError(
                f"Document {document_id} contains no text to chunk"
            )

        chunks: list[DocumentChunk] = []
        chunk_index = 0

        # Buffer of words carried over for overlap, with page tracking.
        overlap_words: list[str] = []
        overlap_page_start: int | None = None  # page where overlap content began

        i = 0
        total_units = len(sentence_units)

        while i < total_units:
            # Start a new chunk with any overlap from the previous chunk.
            current_words: list[str] = list(overlap_words)
            current_pages: set[int] = set()
            if overlap_page_start is not None:
                current_pages.add(overlap_page_start)

            chunk_start_page: int | None = None
            chunk_end_page: int | None = None

            # Accumulate sentences until we reach chunk_size.
            while i < total_units:
                page_num, sentence = sentence_units[i]
                sentence_words = sentence.split()

                if chunk_start_page is None:
                    chunk_start_page = page_num
                chunk_end_page = page_num
                current_pages.add(page_num)

                tentative_words = current_words + sentence_words
                if _approximate_token_count(" ".join(tentative_words)) > self._settings.chunk_size and current_words:
                    # Current chunk is full; emit it before adding this sentence.
                    break

                current_words.extend(sentence_words)
                i += 1

            # Emit the chunk if it has meaningful content.
            chunk_text = " ".join(current_words).strip()
            if chunk_text and _approximate_token_count(chunk_text) >= self._settings.min_chunk_size:
                if chunk_start_page is not None and chunk_end_page is not None:
                    chunk = DocumentChunk(
                        chunk_id=uuid5(
                            _CHUNK_ID_NAMESPACE,
                            f"{document_id}:{chunk_index}",
                        ),
                        document_id=doc_uuid,
                        chunk_index=chunk_index,
                        page_start=chunk_start_page,
                        page_end=chunk_end_page,
                        text=chunk_text,
                        approximate_token_count=_approximate_token_count(chunk_text),
                    )
                    chunks.append(chunk)
                    chunk_index += 1

            # Compute overlap for the next chunk: take the last
            # `chunk_overlap` approximate tokens (words) of this chunk.
            if current_words:
                overlap_words = self._last_n_words(
                    current_words, self._settings.chunk_overlap
                )
                # Track the page of the earliest overlap word.
                # Approximate: use chunk_end_page as the overlap page start.
                overlap_page_start = chunk_end_page
            else:
                overlap_words = []
                overlap_page_start = None

        # Post-process: merge any chunks below min_chunk_size with the
        # following chunk when possible, preserving page provenance.
        chunks = self._merge_small_chunks(chunks)

        # Re-index after merging.
        for idx, chunk in enumerate(chunks):
            chunk.chunk_index = idx
            chunk.chunk_id = uuid5(
                _CHUNK_ID_NAMESPACE,
                f"{document_id}:{idx}",
            )

        return chunks

    @staticmethod
    def _last_n_words(words: list[str], n: int) -> list[str]:
        """Return the last ``n`` words from a list."""
        if n <= 0:
            return []
        return words[-n:]

    def _merge_small_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        """Merge chunks below min_chunk_size with the next chunk.

        Preserves page provenance by extending page_end rather than shifting
        page numbers.
        """
        if len(chunks) < 2:
            return chunks

        merged: list[DocumentChunk] = []
        i = 0
        while i < len(chunks):
            current = chunks[i]
            if (
                _approximate_token_count(current.text) < self._settings.min_chunk_size
                and i + 1 < len(chunks)
            ):
                next_chunk = chunks[i + 1]
                merged_text = (current.text + " " + next_chunk.text).strip()
                merged.append(
                    DocumentChunk(
                        chunk_id=current.chunk_id,
                        document_id=current.document_id,
                        chunk_index=current.chunk_index,
                        page_start=current.page_start,
                        page_end=next_chunk.page_end,
                        text=merged_text,
                        approximate_token_count=_approximate_token_count(merged_text),
                    )
                )
                i += 2
            else:
                merged.append(current)
                i += 1
        return merged


def create_text_chunker(settings: Settings | None = None) -> TextChunker:
    """Factory that returns a :class:`TextChunker` implementation."""
    return _TextChunkerImpl(settings=settings)
