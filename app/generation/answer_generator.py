"""Grounded answer generation service.

Orchestrates the complete answer generation workflow:
1. Retrieve hybrid evidence via HybridRetriever
2. Build structured context via ContextBuilder
3. Check evidence sufficiency
4. Generate answer via Gemini LLM
5. Validate response and resolve citations
6. Return structured QuestionAnswer
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    LLMGenerationError,
    RetrievalError,
)
from app.core.interfaces import (
    HybridRetriever,
    ContextBuilder,
    LLMProvider,
)
from app.core.models import (
    ContextBuilderResult,
    ContextChunk,
    HybridChunkResult,
    QuestionAnswer,
    RetrievalMetadata,
    SourceReference,
)
from app.generation.gemini_client import _GeminiGenerationClient


logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Orchestrates the complete grounded answer generation workflow."""

    def __init__(
        self,
        hybrid_retriever: Any,  # HybridRetriever
        context_builder: Any,  # ContextBuilder
        llm_provider: Any,  # LLMProvider or _GeminiGenerationClient
        settings: Settings | None = None,
    ) -> None:
        self._hybrid_retriever = hybrid_retriever
        self._context_builder = context_builder
        self._llm_provider = llm_provider
        self._settings = settings or get_settings()

    def _check_evidence_sufficiency(
        self,
        hybrid_results: list,  # list[HybridChunkResult]
        context_result: Any,  # ContextBuilderResult
    ) -> bool:
        """Determine if retrieved evidence is sufficient for answer generation.

        Conservative policy:
        - At least one chunk must be available
        - Context must not be empty
        - Total tokens must be > 0

        Returns:
            True if evidence appears sufficient, False otherwise
        """
        if not hybrid_results:
            logger.info("No hybrid results returned")
            return False

        if not context_result.chunks:
            logger.info("No context chunks after building")
            return False

        if context_result.total_approximate_tokens <= 0:
            logger.info("Total tokens is zero")
            return False

        return True

    def _build_citations(
        self,
        context_chunks: list,  # list[ContextChunk]
        evidence_ids: list[str],
        doc_id: UUID | None = None,
    ) -> list:  # list[SourceReference]
        """Build source references from context chunks and model's evidence IDs.

        Args:
            context_chunks: Chunks included in context
            evidence_ids: Evidence IDs referenced by the model (E1, E2, ...)
            doc_id: Optional document ID for filtering

        Returns:
            List of SourceReference objects
        """
        from app.core.models import SourceReference

        # Map evidence IDs to chunks (E1 -> index 0, E2 -> index 1, etc.)
        id_to_chunk = {}
        for i, ctx_chunk in enumerate(context_chunks):
            eid = f"E{i + 1}"
            id_to_chunk[eid] = ctx_chunk.chunk

        sources: list = []
        seen_chunk_ids: set[UUID] = set()

        for eid in evidence_ids:
            if eid not in id_to_chunk:
                logger.warning("Model referenced unknown evidence ID: %s", eid)
                continue

            chunk = id_to_chunk[eid]
            # Deduplicate by chunk_id
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)

            sources.append(SourceReference(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
            ))

        return sources


class AnswerGenerator:
    """Orchestrates the complete grounded answer generation workflow."""

    def __init__(
        self,
        hybrid_retriever: Any,  # HybridRetriever
        context_builder: Any,  # ContextBuilder
        llm_provider: Any,  # LLMProvider or _GeminiGenerationClient
        settings: Settings | None = None,
    ) -> None:
        self._hybrid_retriever = hybrid_retriever
        self._context_builder = context_builder
        self._llm_provider = llm_provider
        self._settings = settings or get_settings()

    def _check_evidence_sufficiency(
        self,
        hybrid_results: list,  # list[HybridChunkResult]
        context_result: Any,  # ContextBuilderResult
    ) -> bool:
        """Determine if retrieved evidence is sufficient for answer generation.

        Conservative policy:
        - At least one chunk must be available
        - Context must not be empty
        - Total tokens must be > 0

        Returns:
            True if evidence appears sufficient, False otherwise
        """
        if not hybrid_results:
            logger.info("No hybrid results returned")
            return False

        if not context_result.chunks:
            logger.info("No context chunks after building")
            return False

        if context_result.total_approximate_tokens <= 0:
            logger.info("Total tokens is zero")
            return False

        return True

    def _build_citations(
        self,
        context_chunks: list,  # list[ContextChunk]
        evidence_ids: list[str],
        doc_id: UUID | None = None,
    ) -> list:  # list[SourceReference]
        """Build source references from context chunks and model's evidence IDs.

        Args:
            context_chunks: Chunks included in context
            evidence_ids: Evidence IDs referenced by the model (E1, E2, ...)
            doc_id: Optional document ID for filtering

        Returns:
            List of SourceReference objects
        """
        from app.core.models import SourceReference

        # Map evidence IDs to chunks (E1 -> index 0, E2 -> index 1, etc.)
        id_to_chunk = {}
        for i, ctx_chunk in enumerate(context_chunks):
            eid = f"E{i + 1}"
            id_to_chunk[eid] = ctx_chunk.chunk

        sources: list = []
        seen_chunk_ids: set = set()

        for eid in evidence_ids:
            if eid not in id_to_chunk:
                logger.warning("Model referenced unknown evidence ID: %s", eid)
                continue

            chunk = id_to_chunk[eid]
            # Deduplicate by chunk_id
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)

            from app.core.models import SourceReference

            sources.append(SourceReference(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
            ))

        return sources

    def generate_answer(
        self,
        question: str,
        document_id: str | None = None,
        final_top_k: int | None = None,
        dense_top_k: int | None = None,
        lexical_top_k: int | None = None,
    ) -> 'QuestionAnswer':
        """Generate a grounded answer to the user's question.

        Workflow:
        1. Retrieve hybrid evidence via HybridRetriever
        2. Build structured context via ContextBuilder
        3. Check evidence sufficiency
        4. Generate answer via LLM provider
        5. Validate response and resolve citations
        7. Return structured QuestionAnswer

        Args:
            question: User's question
            document_id: Optional document ID to scope search
            final_top_k: Override for final top-K
            dense_top_k: Override for dense retrieval top-K
            lexical_top_k: Override for lexical retrieval top-K

        Returns:
            Structured QuestionAnswer

        Raises:
            AppError: If any step fails
        """
        from app.core.models import QuestionAnswer, SourceReference, RetrievalMetadata
        from uuid import UUID

        logger.info("Generating answer for question: %s...", question[:100])

        if not question.strip():
            raise AppError("Question cannot be empty")

        try:
            # Step 1: Hybrid retrieval
            logger.debug("Starting hybrid retrieval")
            hybrid_results = self._hybrid_retriever.retrieve(
                query=question,
                document_id=document_id,
                final_top_k=self._settings.final_top_k,
            )

            if not hybrid_results:
                logger.info("No hybrid results found")
                return QuestionAnswer(
                    question=question,
                    answer="I couldn't find sufficient evidence in the provided document to answer this confidently.",
                    document_id=UUID(document_id) if document_id else None,
                    sources=[],
                    retrieval_metadata=RetrievalMetadata(
                        total_chunks_retrieved=0,
                    ),
                )

            # Step 2: Build context
            logger.debug("Building context from hybrid results")
            context_result = self._context_builder.build(
                hybrid_results=hybrid_results,
            )

            # Step 3: Check evidence sufficiency
            if not self._check_evidence_sufficiency(hybrid_results, None):
                logger.info("Evidence judged insufficient")
                return QuestionAnswer(
                    question=question,
                    answer="I couldn't find sufficient evidence in the provided document to answer this confidently.",
                    document_id=UUID(document_id) if document_id else None,
                    sources=[],
                    retrieval_metadata=RetrievalMetadata(
                        total_chunks_retrieved=len(hybrid_results),
                    ),
                )

            # Step 4: Build context chunks for LLM
            context_chunks = context_result.chunks
            logger.debug("Generating answer via LLM with %d context chunks", len(context_chunks))

            # Step 5: Generate answer via LLM
            llm_response = self._llm_provider.generate_answer(
                question=question,
                context_chunks=context_chunks,
            )

            # Step 5: Build citations
            sources = self._build_citations(
                context_chunks=context_result.chunks,
                evidence_ids=llm_response.get("evidence_ids", []),
            )

            # Step 6: Construct final answer
            answer_text = llm_response.get("answer", "").strip()
            if not answer_text:
                raise AppError("LLM returned empty answer")

            return QuestionAnswer(
                question=question,
                answer=llm_response["answer"],
                document_id=UUID(document_id) if document_id else None,
                sources=sources,
                retrieval_metadata=RetrievalMetadata(
                    total_chunks_retrieved=len(hybrid_results),
                    dense_score=None,
                    lexical_score=None,
                    rerank_applied=True,
                ),
            )

        except Exception as exc:
            logger.error("Answer generation failed: %s", exc)
            raise


def create_answer_generator(
    hybrid_retriever: Any | None = None,
    context_builder: Any | None = None,
    llm_provider: Any | None = None,
    settings: Settings | None = None,
) -> 'AnswerGenerator':
    """Factory that builds an AnswerGenerator with default implementations."""
    if hybrid_retriever is None:
        from app.retrieval.hybrid_retriever import create_hybrid_retriever
        hybrid_retriever = create_hybrid_retriever(settings=settings)
    if context_builder is None:
        from app.retrieval.context_builder import create_context_builder
        context_builder = create_context_builder(settings=settings)
    if llm_provider is None:
        from app.generation.gemini_client import create_generation_client
        llm_provider = create_generation_client(settings=settings)

    return AnswerGenerator(
        hybrid_retriever=hybrid_retriever,
        context_builder=context_builder,
        llm_provider=llm_provider,
        settings=settings,
    )