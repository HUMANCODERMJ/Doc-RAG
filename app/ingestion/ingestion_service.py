"""Ingestion pipeline orchestration.

Coordinates the Milestone 2 ingestion components:

1. :class:`app.core.interfaces.PDFExtractor` — extract text page-by-page.
2. :class:`app.core.interfaces.TextCleaner` — clean each page's text.
3. :class:`app.core.interfaces.TextChunker` — split cleaned pages into chunks.

The orchestration component wires dependencies together without duplicating
their logic. It returns extracted pages and document chunks; it does not
generate embeddings, store vectors, or update document status to `INDEXED`.
"""

from __future__ import annotations

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.interfaces import (
    PDFExtractor,
    TextChunker,
    TextCleaner,
)
from app.core.models import DocumentChunk, ExtractedPage


class IngestionResult:
    """Result of running the ingestion pipeline on a single document."""

    def __init__(
        self,
        document_id: str,
        pages: list[ExtractedPage],
        chunks: list[DocumentChunk],
    ) -> None:
        self.document_id = document_id
        self.pages = pages
        self.chunks = chunks

    @property
    def page_count(self) -> int:
        """Number of extracted pages (including empty pages)."""
        return len(self.pages)

    @property
    def chunk_count(self) -> int:
        """Number of produced chunks."""
        return len(self.chunks)

    @property
    def has_extractable_text(self) -> bool:
        """True if at least one page contains extractable text."""
        return any(page.text.strip() for page in self.pages)


class IngestionService:
    """Coordinates PDF extraction, text cleaning, and chunking."""

    def __init__(
        self,
        pdf_extractor: PDFExtractor,
        text_cleaner: TextCleaner,
        text_chunker: TextChunker,
        settings: Settings | None = None,
    ) -> None:
        self._pdf_extractor = pdf_extractor
        self._text_cleaner = text_cleaner
        self._text_chunker = text_chunker
        self._settings = settings or get_settings()

    def ingest(self, document_id: str, file_path: str) -> IngestionResult:
        """Run the full ingestion pipeline on a PDF file.

        Steps:
            1. Extract raw text page-by-page from the PDF.
            2. Clean each page's text independently.
            3. Chunk the cleaned pages into document chunks.

        Args:
            document_id: Identifier for the document.
            file_path: Path to the PDF file.

        Returns:
            An :class:`IngestionResult` containing the extracted pages and
            produced chunks.

        Raises:
            AppError: If any pipeline step fails (wraps underlying errors).
        """
        # Step 1: PDF extraction.
        try:
            extracted_pages = self._pdf_extractor.extract(file_path)
        except AppError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrap unexpected errors
            raise AppError(
                f"PDF extraction failed for '{file_path}': {exc}"
            ) from exc

        # Step 2: Text cleaning (page by page, preserving page identity).
        cleaned_pages: list[ExtractedPage] = []
        for page in extracted_pages:
            try:
                cleaned_text = self._text_cleaner.clean(page.text)
            except Exception as exc:  # noqa: BLE001
                raise AppError(
                    f"Text cleaning failed for page {page.page_number} of "
                    f"document {document_id}: {exc}"
                ) from exc

            cleaned_pages.append(
                ExtractedPage(
                    document_id=page.document_id,
                    page_number=page.page_number,
                    text=cleaned_text,
                )
            )

        # Step 3: Text chunking.
        try:
            chunks = self._text_chunker.chunk(document_id, cleaned_pages)
        except AppError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrap unexpected errors
            raise AppError(
                f"Text chunking failed for document {document_id}: {exc}"
            ) from exc

        return IngestionResult(
            document_id=document_id,
            pages=cleaned_pages,
            chunks=chunks,
        )


def create_ingestion_service(
    pdf_extractor: PDFExtractor | None = None,
    text_cleaner: TextCleaner | None = None,
    text_chunker: TextChunker | None = None,
    settings: Settings | None = None,
) -> IngestionService:
    """Factory that builds an :class:`IngestionService` with default
    implementations when none are supplied."""
    if pdf_extractor is None:
        from app.ingestion.pdf_extractor import create_pdf_extractor

        pdf_extractor = create_pdf_extractor()
    if text_cleaner is None:
        from app.ingestion.text_cleaner import create_text_cleaner

        text_cleaner = create_text_cleaner()
    if text_chunker is None:
        from app.ingestion.chunker import create_text_chunker

        text_chunker = create_text_chunker(settings=settings)

    return IngestionService(
        pdf_extractor=pdf_extractor,
        text_cleaner=text_cleaner,
        text_chunker=text_chunker,
        settings=settings,
    )
