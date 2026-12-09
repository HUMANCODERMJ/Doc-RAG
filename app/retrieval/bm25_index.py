"""BM25 lexical index implementation.

Implements a custom BM25 algorithm without external search frameworks.
Each DocumentChunk is treated as one BM25 document.

BM25 Formula:
    score(D, Q) = sum_{q in Q} IDF(q) * (f(q,D) * (k1 + 1)) / (f(q,D) + k1 * (1 - b + b * |D| / avgdl))

Where:
- f(q,D) = term frequency of query term q in document D
- |D| = document length (number of tokens)
- avgdl = average document length across all indexed documents
- k1 = term frequency saturation parameter (default 1.5)
- b = document length normalization parameter (default 0.75)
- IDF = inverse document frequency

IDF convention used: log((N - df(q) + 0.5) / (df(q) + 0.5) + 1)
This is the BM25+ variant that avoids negative IDF values.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import LexicalIndexError
from app.core.interfaces import LexicalSearchProvider
from app.core.models import DocumentChunk
from app.retrieval.lexical_tokenizer import tokenize

logger = logging.getLogger(__name__)


@dataclass
class BM25ChunkMetadata:
    """Metadata for a chunk stored in the BM25 index."""
    chunk_id: UUID
    document_id: UUID
    chunk_index: int
    page_start: int
    page_end: int
    approximate_token_count: int
    text: str
    tokens: list[str] = field(default_factory=list)


class BM25Index:
    """BM25 lexical index for DocumentChunk objects.

    Maintains an inverted index mapping terms to chunk IDs with frequencies.
    Supports adding, replacing, deleting, and searching chunks.
    Calculates BM25 scores with configurable k1 and b parameters.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._k1 = k1 if k1 is not None else self._settings.bm25_k1
        self._b = b if b is not None else self._settings.bm25_b

        # Chunk metadata by chunk_id
        self._chunks: dict[UUID, BM25ChunkMetadata] = {}

        # Inverted index: term -> {chunk_id: term_frequency}
        self._term_index: dict[str, dict[UUID, int]] = defaultdict(dict)

        # Document frequency: term -> number of chunks containing the term
        self._doc_freq: Counter[str] = Counter()

        # Precomputed values
        self._avgdl: float = 0.0
        self._total_tokens: int = 0

        # Document-to-chunks mapping for efficient document-level operations
        self._doc_chunks: dict[UUID, set[UUID]] = defaultdict(set)

    @property
    def k1(self) -> float:
        return self._k1

    @property
    def b(self) -> float:
        return self._b

    @property
    def stats(self) -> dict[str, Any]:
        """Return current index statistics."""
        return {
            "num_chunks": len(self._chunks),
            "num_terms": len(self._doc_freq),
            "avgdl": self._avgdl,
            "k1": self._k1,
            "b": self._b,
        }

    # ---- Statistics maintenance ----

    def _recompute_statistics(self) -> None:
        """Recompute average document length and total tokens."""
        if not self._chunks:
            self._avgdl = 0.0
            self._total_tokens = 0
            return

        self._total_tokens = sum(len(c.tokens) for c in self._chunks.values())
        self._avgdl = self._total_tokens / len(self._chunks)

    def _update_term_frequency(self, chunk_id: UUID, term: str, new_tf: int) -> None:
        """Update term frequency for a chunk."""
        if new_tf <= 0:
            # Remove term from chunk
            if chunk_id in self._term_index[term]:
                del self._term_index[term][chunk_id]
                if not self._term_index[term]:
                    del self._term_index[term]
                # Update document frequency
                self._doc_freq[term] -= 1
                if self._doc_freq[term] <= 0:
                    del self._doc_freq[term]
        else:
            # Set or update term frequency
            self._term_index[term][chunk_id] = new_tf
            # Ensure document frequency is at least 1 if term is present in this chunk
            if self._doc_freq[term] == 0:
                self._doc_freq[term] = 1

    # ---- Public API ----

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Add chunks to the index.

        Args:
            chunks: List of DocumentChunk objects to index.

        Raises:
            LexicalIndexError: If the operation fails.
        """
        try:
            for chunk in chunks:
                self._add_single_chunk(chunk)
            self._recompute_statistics()
            logger.info("Added %d chunks to BM25 index (total: %d)", len(chunks), len(self._chunks))
        except Exception as exc:  # noqa: BLE001
            raise LexicalIndexError(f"Failed to add chunks to BM25 index: {exc}") from exc

    def _add_single_chunk(self, chunk: DocumentChunk) -> None:
        """Add a single chunk to the index."""
        chunk_id = chunk.chunk_id
        doc_id = chunk.document_id

        # Tokenize chunk text
        tokens = tokenize(chunk.text)

        # Create metadata
        metadata = BM25ChunkMetadata(
            chunk_id=chunk_id,
            document_id=doc_id,
            chunk_index=chunk.chunk_index,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            approximate_token_count=chunk.approximate_token_count,
            text=chunk.text,
            tokens=tokens,
        )

        # Store metadata
        self._chunks[chunk_id] = metadata
        self._doc_chunks[doc_id].add(chunk_id)

        # Build term frequencies for this chunk
        term_freqs = Counter(tokens)
        for term, tf in term_freqs.items():
            self._term_index[term][chunk_id] = tf

        # Update document frequencies
        for term in term_freqs:
            self._doc_freq[term] += 1

    def remove_document(self, document_id: str | UUID) -> None:
        """Remove all chunks belonging to a document.

        Args:
            document_id: UUID of the document to remove.

        Raises:
            LexicalIndexError: If the operation fails.
        """
        doc_id = UUID(document_id) if isinstance(document_id, str) else document_id
        try:
            chunk_ids = self._doc_chunks.get(doc_id, set())
            if not chunk_ids:
                logger.debug("No chunks found for document %s in BM25 index", doc_id)
                return

            for chunk_id in chunk_ids:
                chunk = self._chunks.pop(chunk_id, None)
                if chunk:
                    # Remove term frequencies for this chunk
                    for term, tf in Counter(chunk.tokens).items():
                        if chunk_id in self._term_index.get(term, {}):
                            del self._term_index[term][chunk_id]
                            if not self._term_index[term]:
                                del self._term_index[term]
                        # Update document frequency
                        self._doc_freq[term] -= 1
                        if self._doc_freq[term] <= 0:
                            del self._doc_freq[term]

            # Remove document from mapping
            self._doc_chunks.pop(doc_id, None)

            self._recompute_statistics()
            logger.info("Removed document %s from BM25 index (%d chunks)", doc_id, len(chunk_ids))
        except Exception as exc:  # noqa: BLE001
            raise LexicalIndexError(f"Failed to remove document from BM25 index: {exc}") from exc

    def replace_document_chunks(self, document_id: str | UUID, new_chunks: list[DocumentChunk]) -> None:
        """Replace all chunks for a document (used during re-indexing).

        Args:
            document_id: UUID of the document.
            new_chunks: New list of chunks for the document.

        Raises:
            LexicalIndexError: If the operation fails.
        """
        # Remove old chunks first
        self.remove_document(document_id)

        # Add new chunks
        if new_chunks:
            self.add_chunks(new_chunks)

    def search(
        self,
        query: str,
        top_k: int,
        document_id: str | UUID | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Search the index with a query.

        Args:
            query: Search query text.
            top_k: Maximum number of results to return.
            document_id: Optional document ID to scope the search.

        Returns:
            List of (DocumentChunk, BM25 score) tuples, ranked by score descending.

        Raises:
            LexicalIndexError: If the search fails.
        """
        if not self._chunks:
            return []

        try:
            query_tokens = tokenize(query)
            if not query_tokens:
                return []

            # Filter chunks by document_id if provided
            candidate_chunk_ids: set[UUID]
            if document_id is not None:
                doc_id = UUID(document_id) if isinstance(document_id, str) else document_id
                candidate_chunk_ids = self._doc_chunks.get(doc_id, set())
                if not candidate_chunk_ids:
                    return []
            else:
                candidate_chunk_ids = set(self._chunks.keys())

            # Score matching chunks
            scores: dict[UUID, float] = defaultdict(float)
            N = len(self._chunks)

            for token in query_tokens:
                if token not in self._term_index:
                    continue

                # Get chunks containing this term (filtered by document if applicable)
                term_chunk_ids = self._term_index[token]
                if document_id is not None:
                    term_chunk_ids = {
                        cid: tf for cid, tf in term_chunk_ids.items()
                        if cid in candidate_chunk_ids
                    }

                if not term_chunk_ids:
                    continue

                # IDF calculation: log((N - df + 0.5) / (df + 0.5) + 1)
                # This is the BM25+ variant that ensures positive IDF
                df = self._doc_freq[token]
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1)

                # Score each candidate chunk for this term
                for chunk_id, tf in term_chunk_ids.items():
                    chunk = self._chunks[chunk_id]
                    doc_len = len(chunk.tokens)

                    # BM25 formula: IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avgdl))
                    if self._avgdl > 0:
                        length_norm = 1 - self._b + self._b * (doc_len / self._avgdl)
                    else:
                        length_norm = 1.0

                    numerator = tf * (self._k1 + 1)
                    denominator = tf + self._k1 * length_norm
                    score = idf * (numerator / denominator)
                    scores[chunk_id] += score

            # Sort by score descending
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

            # Convert to DocumentChunk objects
            results: list[tuple[DocumentChunk, float]] = []
            for chunk_id, score in ranked[:top_k]:
                chunk_metadata = self._chunks[chunk_id]
                chunk = DocumentChunk(
                    chunk_id=chunk_metadata.chunk_id,
                    document_id=chunk_metadata.document_id,
                    chunk_index=chunk_metadata.chunk_index,
                    page_start=chunk_metadata.page_start,
                    page_end=chunk_metadata.page_end,
                    text=chunk_metadata.text,
                    approximate_token_count=chunk_metadata.approximate_token_count,
                )
                results.append((chunk, score))

            return results

        except Exception as exc:  # noqa: BLE001
            raise LexicalIndexError(f"BM25 search failed: {exc}") from exc

    # ---- Persistence ----

    def save(self, persist_directory: str) -> None:
        """Persist the BM25 index to disk.

        Uses atomic write (temp file + rename) to avoid partial files.

        Args:
            persist_directory: Directory to save the index file.

        Raises:
            LexicalIndexError: If the operation fails.
        """
        try:
            Path(persist_directory).mkdir(parents=True, exist_ok=True)
            index_path = Path(persist_directory) / "bm25_index.json"

            # Prepare serializable data
            data = {
                "version": 1,
                "k1": self._k1,
                "b": self._b,
                "chunks": [],
                "doc_freq": dict(self._doc_freq),
                "doc_chunks": {
                    str(doc_id): [str(cid) for cid in cids]
                    for doc_id, cids in self._doc_chunks.items()
                },
            }

            for chunk_meta in self._chunks.values():
                data["chunks"].append({
                    "chunk_id": str(chunk_meta.chunk_id),
                    "document_id": str(chunk_meta.document_id),
                    "chunk_index": chunk_meta.chunk_index,
                    "page_start": chunk_meta.page_start,
                    "page_end": chunk_meta.page_end,
                    "approximate_token_count": chunk_meta.approximate_token_count,
                    "text": chunk_meta.text,
                    "tokens": chunk_meta.tokens,
                })

            # Atomic write: write to temp file then rename
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=persist_directory,
                delete=False,
                suffix=".tmp",
            ) as tmp:
                json.dump(data, tmp, separators=(",", ":"))
                tmp_path = tmp.name

            os.replace(tmp_path, index_path)
            logger.info("Saved BM25 index to %s (%d chunks, %d terms)",
                       index_path, len(self._chunks), len(self._doc_freq))

        except Exception as exc:  # noqa: BLE001
            raise LexicalIndexError(f"Failed to save BM25 index: {exc}") from exc

    @classmethod
    def load(
        cls,
        persist_directory: str,
        settings: Settings | None = None,
    ) -> "BM25Index":
        """Load a BM25 index from disk.

        Args:
            persist_directory: Directory containing the index file.
            settings: Optional Settings for BM25 parameters.

        Returns:
            Loaded BM25Index instance.

        Raises:
            LexicalIndexError: If the index file is missing, corrupt, or invalid.
        """
        index_path = Path(persist_directory) / "bm25_index.json"
        if not index_path.exists():
            raise LexicalIndexError(f"BM25 index file not found: {index_path}")

        try:
            with open(index_path, "r") as f:
                data = json.load(f)

            # Validate version
            version = data.get("version", 0)
            if version != 1:
                raise LexicalIndexError(f"Unsupported BM25 index version: {version}")

            # Load parameters
            k1 = data.get("k1", 1.5)
            b = data.get("b", 0.75)

            # Create index instance
            index = cls(settings=settings, k1=k1, b=b)

            # Load chunks
            for chunk_data in data.get("chunks", []):
                chunk_meta = BM25ChunkMetadata(
                    chunk_id=UUID(chunk_data["chunk_id"]),
                    document_id=UUID(chunk_data["document_id"]),
                    chunk_index=chunk_data["chunk_index"],
                    page_start=chunk_data["page_start"],
                    page_end=chunk_data["page_end"],
                    approximate_token_count=chunk_data["approximate_token_count"],
                    text=chunk_data["text"],
                    tokens=chunk_data["tokens"],
                )
                index._chunks[chunk_meta.chunk_id] = chunk_meta
                index._doc_chunks[chunk_meta.document_id].add(chunk_meta.chunk_id)

            # Load term index from chunk tokens
            for chunk_meta in index._chunks.values():
                term_freqs = Counter(chunk_meta.tokens)
                for term, tf in term_freqs.items():
                    index._term_index[term][chunk_meta.chunk_id] = tf

            # Load document frequencies
            index._doc_freq = Counter(data.get("doc_freq", {}))

            # Load doc-chunks mapping
            for doc_id_str, chunk_id_strs in data.get("doc_chunks", {}).items():
                doc_id = UUID(doc_id_str)
                index._doc_chunks[doc_id] = {UUID(cid) for cid in chunk_id_strs}

            # Recompute statistics
            index._recompute_statistics()

            logger.info("Loaded BM25 index from %s (%d chunks, %d terms)",
                       index_path, len(index._chunks), len(index._doc_freq))
            return index

        except LexicalIndexError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LexicalIndexError(f"Failed to load BM25 index: {exc}") from exc

    def clear(self) -> None:
        """Clear all data from the index (for testing)."""
        self._chunks.clear()
        self._term_index.clear()
        self._doc_freq.clear()
        self._doc_chunks.clear()
        self._avgdl = 0.0
        self._total_tokens = 0


def create_bm25_index(
    settings: Settings | None = None,
    k1: float | None = None,
    b: float | None = None,
) -> BM25Index:
    """Factory that returns a BM25Index instance."""
    return BM25Index(settings=settings, k1=k1, b=b)