"""PDF text extraction using pypdf.

Implements the :class:`app.core.interfaces.PDFExtractor` protocol by reading a
PDF file page-by-page and returning :class:`app.core.models.ExtractedPage`
models with preserved one-based page numbers.

Extraction is intentionally independent of text cleaning and chunking: each
page's raw text is returned as-is, including empty pages, so that page numbers
are never shifted or lost downstream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import EmptyDocumentError, InvalidPDFError
from app.core.interfaces import PDFExtractor
from app.core.models import ExtractedPage


class _PDFExtractorImpl(PDFExtractor):
    """Concrete PDF extractor backed by pypdf."""

    def extract(self, file_path: str) -> list[ExtractedPage]:
        """Extract text page-by-page from a PDF file.

        Args:
            file_path: Path to the PDF file.

        Returns:
            A list of :class:`ExtractedPage` models ordered by one-based page
            number. Empty pages are preserved with an empty text field.

        Raises:
            FileNotFoundError: If the file does not exist.
            InvalidPDFError: If the file is not a valid or readable PDF.
            EmptyDocumentError: If every page contains no extractable text.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if not path.is_file():
            raise InvalidPDFError(f"Path is not a regular file: {file_path}")

        try:
            reader = PdfReader(str(path))
        except PdfReadError as exc:
            raise InvalidPDFError(
                f"Failed to read PDF '{file_path}': {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - wrap unexpected pypdf errors
            raise InvalidPDFError(
                f"Failed to open PDF '{file_path}': {exc}"
            ) from exc

        # Detect encrypted PDFs before attempting page extraction.
        if getattr(reader, "is_encrypted", False):
            raise InvalidPDFError(
                f"PDF is encrypted and cannot be extracted: {file_path}"
            )

        pages: list[ExtractedPage] = []
        total_pages = len(reader.pages)

        for index, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - isolate per-page failures
                # A single unreadable page should not fail the whole document.
                # Preserve the page number with empty text so downstream
                # numbering stays stable.
                raw_text = ""

            pages.append(
                ExtractedPage(
                    document_id=uuid4(),
                    page_number=index,
                    text=raw_text or "",
                )
            )

        if not any(page.text.strip() for page in pages):
            raise EmptyDocumentError(
                f"PDF contains no extractable text: {file_path}"
            )

        return pages


def create_pdf_extractor() -> PDFExtractor:
    """Factory that returns a :class:`PDFExtractor` implementation."""
    return _PDFExtractorImpl()
