"""Tidy extracted page text without changing where it came from."""

import re
import unicodedata
from dataclasses import replace

from app.ingestion.pdf_loader import PageRecord

# Single characters that stand for two or three letters.
LIGATURES = str.maketrans(
    {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}
)
# First halves of words that normally keep their hyphen at a line break.
# Kept intentionally small and conservative to avoid preserving broken words
# like "re-\nquire" or "sub-\nmit".
KEEP_HYPHEN_PREFIXES = {
    "on",
    "non",
    "self",
    "full",
    "part",
    "follow",
    "well",
    "multi",
    "long",
    "short",
    "risk",
    "cross",
    "high",
    "low",
    "real",
    "open",
    "role",
    "zero",
}


def _fix_hyphen_breaks(text: str) -> str:
    """Repair words that were split across two lines."""
    lowered = text.lower()

    def join(match: re.Match[str]) -> str:
        first, second = match.group(1), match.group(2)
        hyphenated = f"{first}-{second}"
        keep = (
            not second[0].islower()  # COVID-19, Finance-HR
            or first.isdigit()  # 3-day
            or (first.isupper() and len(first) >= 2)  # HR-policy, API-key
            or first.lower() in KEEP_HYPHEN_PREFIXES
            or hyphenated.lower() in lowered  # written that way elsewhere
        )
        return hyphenated if keep else first + second

    return re.sub(r"(\w+)-[ \t]*\n[ \t]*(\w+)", join, text)


def clean_text(text: str) -> str:
    """Return a tidier copy of the text. Line structure is preserved."""
    text = unicodedata.normalize("NFC", text).translate(LIGATURES)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\u00ad[ \t]*\n?", "", text)  # invisible soft hyphens
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)  # control characters
    text = _fix_hyphen_breaks(text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)  # runs of spaces
    text = re.sub(r" ?\n ?", "\n", text)  # spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)  # runs of blank lines
    return text.strip()


def clean_pages(pages: list[PageRecord]) -> list[PageRecord]:
    """Clean every page's text, keeping metadata and original raw_text."""
    return [
        replace(
            page,
            text=clean_text(page.text),
            raw_text=page.text if page.raw_text is None else page.raw_text,
        )
        for page in pages
    ]
