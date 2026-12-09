"""Context builder for LLM generation.

Converts ranked hybrid retrieval results into structured evidence context
suitable for LLM generation, respecting token budgets and provenance.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import RetrievalError
from app.core.models import (
    ContextBuilderResult,
    ContextChunk,
    DocumentChunk,
    HybridChunkResult,
)


logger = logging.getLogger(__name__)


class ContextBuilder:
    """Builds structured evidence context from hybrid retrieval results.

    Responsibilities:
    - Accept ranked hybrid results.
    - Select the final number of chunks within token budget.
    - Preserve document and page provenance.
    - Avoid duplicate chunks.
    - Preserve relevance order.
    - Return structured evidence, not pre-written LLM prompts.
    - Does not call Gemini or generate prompts.
    """

    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._final_top_k = self._settings.final_top_k
        self._token_budget = self._settings.context_token_budget

    def build(
        self,
        hybrid_results: list,  # list[HybridChunkResult]
        final_top_k: int | None = None,
        token_budget: int | None = None,
    ) -> ContextBuilderResult:
        """Build structured evidence context from hybrid retrieval results.

        Args:
            hybrid_results: Ranked hybrid retrieval results from HybridRetriever.
            final_top_k: Maximum number of chunks to include (overrides config).
            token_budget: Approximate token budget (overrides config).

        Returns:
            ContextBuilderResult with selected chunks, metadata, and budget info.

        Raises:
            RetrievalError: If context building fails.
        """
        try:
            if not hybrid_results:
                return ContextBuilderResult(
                    query="",
                    chunks=[],
                    total_approximate_tokens=0,
                    token_budget=token_budget or self._token_budget,
                    budget_exceeded=False,
                    chunks_skipped=0,
                )

            k = final_top_k or self._final_top_k
            budget = token_budget or self._token_budget

            # Limit to final top-K first
            candidates = hybrid_results[:k]

            # Build context respecting token budget
            selected_chunks: list[ContextChunk] = []
            total_tokens = 0
            chunks_skipped = 0

            for hybrid_result in candidates:
                chunk = hybrid_result.chunk
                token_count = chunk.approximate_token_count

                # Check if adding this chunk would exceed budget
                if total_tokens + token_count > budget:
                    # If no chunks selected yet and first chunk exceeds budget,
                    # include it anyway (critical information)
                    if not selected_chunks:
                        logger.warning(
                            "First chunk (%d tokens) exceeds budget (%d); including anyway",
                            token_count, budget
                        )
                        selected_chunks.append(ContextChunk(
                            chunk=chunk,
                            hybrid_rank=hybrid_result.final_rank,
                            rrf_score=hybrid_result.rrf_score,
                            approximate_token_count=token_count,
                        ))
                        total_tokens += token_count
                    else:
                        # Skip this chunk and continue to next
                        chunks_skipped += 1
                        logger.debug(
                            "Skipping chunk %s (%d tokens) to stay within budget",
                            chunk.chunk_id, token_count
                        )
                        continue
                else:
                    selected_chunks.append(ContextChunk(
                        chunk=chunk,
                        hybrid_rank=hybrid_result.final_rank,
                        rrf_score=hybrid_result.rrf_score,
                        approximate_token_count=token_count,
                    ))
                    total_tokens += token_count

            # Set query from first chunk's document if available
            query = ""
            if hybrid_results:
                # We don't have query in HybridChunkResult, so leave empty
                # Could be added as a parameter if needed
                pass

            budget_exceeded = total_tokens > budget

            return ContextBuilderResult(
                query=query,
                chunks=selected_chunks,
                total_approximate_tokens=total_tokens,
                token_budget=budget,
                budget_exceeded=budget_exceeded,
                chunks_skipped=chunks_skipped,
            )

        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(
                f"Context building failed: {exc}", cause=exc
            ) from exc


def create_context_builder(
    settings: Settings | None = None,
) -> ContextBuilder:
    """Factory that builds a :class:`ContextBuilder`."""
    return ContextBuilder(settings=settings)