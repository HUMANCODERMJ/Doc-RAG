"""Pytest fixtures for Milestone 2 and 3 tests.

Provides helpers to generate in-memory PDF documents for testing without
external file dependencies.
"""

from __future__ import annotations

from typing import Callable

import os
import pytest

from app.core.config import reset_settings


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch):
    """Provide test credentials and reset cached settings around each test."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-12345")
    reset_settings()
    yield
    reset_settings()


def _pdf_obj(num: int, content: bytes, parts: list[bytes]) -> int:
    """Append a numbered PDF object and return its byte offset."""
    offset = sum(len(p) for p in parts)
    parts.append(f"{num} 0 obj\n".encode())
    parts.append(content)
    parts.append(b"\nendobj\n")
    return offset


def create_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a valid multi-page PDF byte stream with extractable text.

    Each entry in ``pages_text`` becomes one PDF page containing that text.
    Uses a shared Helvetica font so pypdf can extract the text.
    """
    parts: list[bytes] = [b"%PDF-1.4\n"]

    # Object 1: Catalog
    o1 = _pdf_obj(1, b"<< /Type /Catalog /Pages 2 0 R >>", parts)
    # Object 2: Pages tree
    kid_refs = " ".join(f"{(6 + i * 2)} 0 R" for i in range(len(pages_text)))
    o2 = _pdf_obj(
        2,
        f"<< /Type /Pages /Kids [{kid_refs}] /Count {len(pages_text)} >>".encode(),
        parts,
    )
    # Object 3: Font
    o3 = _pdf_obj(
        3,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>",
        parts,
    )
    # Object 4: Shared page resources
    o4 = _pdf_obj(4, b"<< /Font << /F1 3 0 R >> >>", parts)

    # Object offsets collected for the xref table
    object_offsets = [o1, o2, o3, o4]

    obj_num = 5
    for text in pages_text:
        # Content stream object
        content_stream = (
            b"BT /F1 12 Tf 50 700 Td ("
            + text.encode("latin-1", errors="replace")
            + b") Tj ET"
        )
        stream_obj = (
            b"<< /Length "
            + str(len(content_stream)).encode()
            + b" >> stream\n"
            + content_stream
            + b"\nendstream"
        )
        content_off = _pdf_obj(obj_num, stream_obj, parts)
        object_offsets.append(content_off)
        # Page object
        page_off = _pdf_obj(
            obj_num + 1,
            (
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                b"/Resources 4 0 R /Contents "
                + str(obj_num).encode()
                + b" 0 R >>"
            ),
            parts,
        )
        object_offsets.append(page_off)
        obj_num += 2

    pdf = b"".join(parts)
    xref_start = len(pdf)

    total_objects = 4 + len(pages_text) * 2
    xref = b"xref\n0 " + str(total_objects + 1).encode() + b"\n"
    xref += b"0000000000 65535 f \n"
    for off in object_offsets:
        xref += f"{off:010d} 00000 n \n".encode()

    xref += (
        b"trailer\n<< /Size "
        + str(total_objects + 1).encode()
        + b" /Root 1 0 R >>\nstartxref\n"
        + str(xref_start).encode()
        + b"\n%%EOF\n"
    )

    return pdf + xref


@pytest.fixture
def pdf_generator() -> Callable[[list[str]], bytes]:
    """Fixture returning a callable that generates PDF bytes from page texts."""
    return create_pdf_bytes


@pytest.fixture
def tmp_pdf_path(tmp_path, pdf_generator) -> Callable[[list[str]], str]:
    """Fixture returning a callable that writes a PDF to tmp_path and returns its path."""

    def _write(pages_text: list[str], name: str = "test.pdf") -> str:
        pdf_path = tmp_path / name
        pdf_path.write_bytes(pdf_generator(pages_text))
        return str(pdf_path)

    return _write


@pytest.fixture
def pdf_path(tmp_pdf_path) -> str:
    """Path to a valid multi-page PDF with extractable text."""
    return tmp_pdf_path(
        [
            " ".join(f"This is sentence {i} on page one with several extra words." for i in range(30)),
            " ".join(f"Page two sentence {i} continues the document with more words." for i in range(30)),
            " ".join(f"Page three sentence {i} concludes the document content here." for i in range(30)),
        ]
    )


@pytest.fixture
def temp_pdf_bytes(tmp_path) -> Callable[[bytes], str]:
    """Fixture returning a callable that writes raw bytes to a temp PDF and returns its path."""

    def _write(data: bytes, name: str = "file.pdf") -> str:
        pdf_path = tmp_path / name
        pdf_path.write_bytes(data)
        return str(pdf_path)

    return _write


@pytest.fixture
def temp_empty_pdf(temp_pdf_bytes) -> str:
    """Path to a PDF with pages that have no extractable text."""
    empty_pdf_bytes = create_pdf_bytes(["", "", ""])
    return temp_pdf_bytes(empty_pdf_bytes)
