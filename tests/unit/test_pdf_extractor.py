"""Unit tests for PDF extraction (Milestone 2)."""

import os
import unittest.mock as mock

import pytest
from pypdf.errors import PdfReadError

from app.core.exceptions import EmptyDocumentError, InvalidPDFError
from app.core.models import ExtractedPage
from app.ingestion.pdf_extractor import create_pdf_extractor


def test_extract_valid_multi_page_pdf(tmp_pdf_path) -> None:
    """A valid multi-page PDF should extract one ExtractedPage per page."""
    path = tmp_pdf_path(["Page one text.", "Page two text."])
    extractor = create_pdf_extractor()
    pages = extractor.extract(path)

    assert len(pages) == 2
    assert all(isinstance(p, ExtractedPage) for p in pages)
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert "Page one text." in pages[0].text
    assert "Page two text." in pages[1].text


def test_extract_preserves_one_based_page_numbers(tmp_pdf_path) -> None:
    """Page numbers must be one-based and preserved in order."""
    path = tmp_pdf_path(["A", "B", "C"])
    extractor = create_pdf_extractor()
    pages = extractor.extract(path)

    assert [p.page_number for p in pages] == [1, 2, 3]


def test_extract_preserves_empty_pages(tmp_pdf_path) -> None:
    """Empty pages must be preserved without shifting subsequent page numbers."""
    path = tmp_pdf_path(["Page 1 text", "", "Page 3 text"])
    extractor = create_pdf_extractor()
    pages = extractor.extract(path)

    assert len(pages) == 3
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert pages[1].text == ""
    assert pages[2].page_number == 3


def test_extract_missing_file_raises_file_not_found() -> None:
    """A missing PDF file should raise FileNotFoundError."""
    extractor = create_pdf_extractor()
    with pytest.raises(FileNotFoundError, match="not found"):
        extractor.extract("/nonexistent/path.pdf")


def test_extract_invalid_pdf_raises_invalid_pdf_error(tmp_path) -> None:
    """A non-PDF file should raise InvalidPDFError."""
    bad_file = tmp_path / "not_a_pdf.pdf"
    bad_file.write_bytes(b"This is not a PDF file at all.")
    extractor = create_pdf_extractor()
    with pytest.raises(InvalidPDFError):
        extractor.extract(str(bad_file))


def test_extract_encrypted_pdf_raises_invalid_pdf_error(
    tmp_pdf_path, monkeypatch
) -> None:
    """An encrypted PDF should raise InvalidPDFError."""
    import pypdf

    path = tmp_pdf_path(["Secret text."])
    extractor = create_pdf_extractor()

    # Mock PdfReader on the extractor module to simulate an encrypted PDF.
    class _EncryptedReader:
        is_encrypted = True

        def __init__(self, *args, **kwargs):
            pass

        @property
        def pages(self):
            return []

    monkeypatch.setattr(
        "app.ingestion.pdf_extractor.PdfReader",
        lambda *args, **kwargs: _EncryptedReader(),
    )

    with pytest.raises(InvalidPDFError, match="encrypted"):
        extractor.extract(path)


def test_extract_no_extractable_text_raises_empty_document_error(
    tmp_pdf_path,
) -> None:
    """A PDF where every page has no text should raise EmptyDocumentError."""
    path = tmp_pdf_path(["", "", ""])
    extractor = create_pdf_extractor()
    with pytest.raises(EmptyDocumentError):
        extractor.extract(path)


def test_extract_single_page_pdf(tmp_pdf_path) -> None:
    """A single-page PDF should return one ExtractedPage."""
    path = tmp_pdf_path(["Only page."])
    extractor = create_pdf_extractor()
    pages = extractor.extract(path)

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].document_id is not None


def test_extract_deterministic_pages_across_calls(tmp_pdf_path) -> None:
    """Extracting the same PDF twice should produce identical page texts."""
    path = tmp_pdf_path(["Deterministic text."])
    extractor = create_pdf_extractor()
    pages1 = extractor.extract(path)
    pages2 = extractor.extract(path)

    assert [p.text for p in pages1] == [p.text for p in pages2]
