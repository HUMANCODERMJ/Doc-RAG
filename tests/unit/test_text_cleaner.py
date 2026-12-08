"""Unit tests for text cleaning (Milestone 2)."""

import pytest

from app.core.interfaces import TextCleaner
from app.ingestion.text_cleaner import create_text_cleaner


@pytest.fixture
def cleaner() -> TextCleaner:
    return create_text_cleaner()


def test_clean_excessive_whitespace(cleaner: TextCleaner) -> None:
    """Multiple spaces should be collapsed to single spaces."""
    result = cleaner.clean("Hello    world")
    assert result == "Hello world"


def test_clean_multiple_line_breaks(cleaner: TextCleaner) -> None:
    """Three or more consecutive newlines should collapse to two (paragraph break)."""
    result = cleaner.clean("Para 1\n\n\n\nPara 2")
    assert result == "Para 1\n\nPara 2"


def test_clean_control_characters(cleaner: TextCleaner) -> None:
    """Control characters (except newline, CR, tab) should be removed."""
    result = cleaner.clean("Hello\x00world\x0b\x1f")
    assert result == "Helloworld"


def test_clean_paragraph_preservation(cleaner: TextCleaner) -> None:
    """Blank lines separating paragraphs should be preserved."""
    input_text = "First paragraph.\n\nSecond paragraph.\n\n\nThird paragraph."
    result = cleaner.clean(input_text)
    assert "First paragraph." in result
    assert "Second paragraph." in result
    assert "Third paragraph." in result
    # paragraph break (blank line) between first and second
    assert "First paragraph.\n\nSecond paragraph." in result


def test_clean_heading_preservation(cleaner: TextCleaner) -> None:
    """Headings should be preserved as-is."""
    input_text = "## Introduction\nThis is the intro."
    result = cleaner.clean(input_text)
    assert "## Introduction" in result


def test_clean_bullet_preservation(cleaner: TextCleaner) -> None:
    """Bullet points should be preserved."""
    input_text = "- Item one\n- Item two\n- Item three"
    result = cleaner.clean(input_text)
    assert "- Item one" in result
    assert "- Item two" in result
    assert "- Item three" in result


def test_clean_hyphenation_handling(cleaner: TextCleaner) -> None:
    """Hyphenated word split across lines should be rejoined."""
    input_text = " This is a hyphen-\nated word."
    result = cleaner.clean(input_text)
    assert "hyphenated" in result
    assert "hyphen-\nated" not in result


def test_clean_empty_input(cleaner: TextCleaner) -> None:
    """Empty string should return empty string."""
    assert cleaner.clean("") == ""


def test_clean_whitespace_only_input(cleaner: TextCleaner) -> None:
    """Whitespace-only string should return empty string."""
    assert cleaner.clean("   \n   \n   ") == ""


def test_clean_number_preservation(cleaner: TextCleaner) -> None:
    """Numbers should be preserved exactly."""
    result = cleaner.clean("The value is 3.14159 and 42.")
    assert "3.14159" in result
    assert "42" in result


def test_clean_technical_terminology(cleaner: TextCleaner) -> None:
    """Technical terminology should not be altered."""
    input_text = "The API endpoint returns JSON data over HTTP/2."
    result = cleaner.clean(input_text)
    assert "API" in result
    assert "JSON" in result
    assert "HTTP/2" in result


def test_clean_url_preservation(cleaner: TextCleaner) -> None:
    """URLs should be preserved."""
    input_text = "Visit https://example.com/path?query=1 for details."
    result = cleaner.clean(input_text)
    assert "https://example.com/path?query=1" in result


def test_clean_punctuation_preservation(cleaner: TextCleaner) -> None:
    """Punctuation should be preserved."""
    input_text = "Hello, world! How are you? I'm fine."
    result = cleaner.clean(input_text)
    assert "Hello, world!" in result
    assert "How are you?" in result
    assert "I'm fine." in result


def test_clean_tab_normalization(cleaner: TextCleaner) -> None:
    """Tabs should be normalized to a single space."""
    result = cleaner.clean("Hello\t\tworld")
    assert result == "Hello world"


def test_clean_none_input_raises_value_error(cleaner: TextCleaner) -> None:
    """None input should raise ValueError."""
    with pytest.raises(ValueError, match="must not be None"):
        cleaner.clean(None)  # type: ignore[arg-type]
