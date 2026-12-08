"""Text cleaning for extracted PDF page content.

Implements the :class:`app.core.interfaces.TextCleaner` protocol by normalizing
whitespace, removing control characters, and handling common PDF extraction
artifacts while preserving paragraph boundaries, headings, bullets, numbers,
technical terminology, and document meaning.

Cleaning is deliberately conservative: line breaks that separate paragraphs are
preserved, and text is never aggressively merged or reflowed.
"""

from __future__ import annotations

import re

from app.core.interfaces import TextCleaner

# Control characters to strip: everything in the C0/C1 ranges except
# newline (\x0a), carriage return (\x0d), and tab (\x09).
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# Internal whitespace runs (spaces) within a line.
_MULTI_SPACE_RE = re.compile(r" +")

# Three or more consecutive newlines indicate excessive blank lines.
_EXCESS_BLANK_RE = re.compile(r"\n{3,}")

# A trailing hyphen at end of line indicates a possible hyphenation artifact
# when the next non-empty line begins with a lowercase letter.
_HYPHEN_LINE_END_RE = re.compile(r"-\s*$")


class _TextCleanerImpl(TextCleaner):
    """Concrete text cleaner."""

    def clean(self, text: str) -> str:
        """Clean and normalize extracted text.

        Args:
            text: Raw extracted page text.

        Returns:
            Cleaned text with normalized whitespace, removed control characters,
            and handled hyphenation artifacts. Paragraph boundaries (blank
            lines) are preserved.

        Raises:
            ValueError: If ``text`` is ``None``.
        """
        if text is None:
            raise ValueError("text must not be None")

        if not text:
            return ""

        # 1. Remove control characters except newlines, carriage returns, tabs.
        text = _CONTROL_CHAR_RE.sub("", text)

        # 2. Normalize line endings to \n.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Replace tabs with a single space.
        text = text.replace("\t", " ")

        # 4. Split into lines for line-by-line processing.
        lines = text.split("\n")
        cleaned_lines: list[str] = []

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # 5. Hyphenation artifact: line ends with hyphen and the next
            #    non-empty line starts with a lowercase letter. Join the word
            #    parts by removing the hyphen and the line break.
            if (
                stripped.endswith("-")
                and i + 1 < len(lines)
                and lines[i + 1].strip()
                and lines[i + 1].strip()[0].islower()
                and lines[i + 1].strip()[0].isalpha()
            ):
                joined = stripped[:-1] + lines[i + 1].strip()
                cleaned_lines.append(joined)
                i += 2
                continue

            if stripped:
                # Normalize internal space runs within the line.
                normalized = _MULTI_SPACE_RE.sub(" ", stripped)
                cleaned_lines.append(normalized)
            else:
                # Preserve blank lines so paragraph boundaries survive.
                cleaned_lines.append("")

            i += 1

        # 6. Rejoin lines.
        result = "\n".join(cleaned_lines)

        # 7. Collapse 3+ consecutive newlines to 2, preserving paragraph breaks.
        result = _EXCESS_BLANK_RE.sub("\n\n", result)

        # 8. Strip leading/trailing whitespace.
        result = result.strip()

        return result


def create_text_cleaner() -> TextCleaner:
    """Factory that returns a :class:`TextCleaner` implementation."""
    return _TextCleanerImpl()
