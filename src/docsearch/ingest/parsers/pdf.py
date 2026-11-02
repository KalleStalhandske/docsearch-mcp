"""PDF parsing with pdfplumber."""

import itertools
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfplumber.page import Page
from pdfplumber.utils.exceptions import PdfminerException

from docsearch.errors import ParseError
from docsearch.ingest.parsers.base import ParsedDocument, ParsedPage

_PARAGRAPH_SPACING_FACTOR = 1.3
_SINGLE_GAP_FACTOR = 1.5
_TOOL_TITLE_PREFIXES = ("microsoft word - ", "microsoft powerpoint - ")
_TOOL_TITLES = frozenset({"untitled", "powerpoint presentation"})


class PdfParser:
    """Extracts text from text-based PDF files, page by page."""

    @property
    def extensions(self) -> frozenset[str]:
        """Lowercase file extensions this parser handles, including the dot."""
        return frozenset({".pdf"})

    def parse(self, path: Path) -> ParsedDocument:
        """Extract the document, raising ParseError if the file cannot be read."""
        # pdfminer raises many unrelated exception types on malformed input, and one
        # bad file must not stop a whole ingestion run.
        try:
            with pdfplumber.open(path) as pdf:
                pages = [
                    _parse_page(page, number) for number, page in enumerate(pdf.pages, start=1)
                ]
                return ParsedDocument(title=usable_title(pdf.metadata), pages=pages)
        except Exception as exc:
            if _is_password_error(exc):
                raise ParseError(f"{path} is password-protected") from exc
            reason = str(exc) or type(exc).__name__
            raise ParseError(f"Could not read {path}: {reason}") from exc


def join_lines(lines: Sequence[Mapping[str, Any]]) -> str:
    """Join extracted lines, inserting blank lines where the vertical spacing is unusually large.

    pdfplumber's plain text output has no paragraph breaks, so they are rebuilt from the
    line positions. Each line needs ``text``, ``top`` and ``bottom``.
    """
    if not lines:
        return ""
    spacings = [
        float(line["top"]) - float(previous["top"]) for previous, line in itertools.pairwise(lines)
    ]
    threshold = _paragraph_threshold(spacings, lines[0])
    parts = [str(lines[0]["text"])]
    for spacing, line in zip(spacings, lines[1:], strict=True):
        parts.append("\n\n" if spacing > threshold else "\n")
        parts.append(str(line["text"]))
    return "".join(parts)


def usable_title(metadata: Mapping[str, Any] | None) -> str | None:
    """Return the embedded title unless it is empty or an authoring tool's default."""
    title = str((metadata or {}).get("Title") or "").strip()
    folded = title.casefold()
    if not title or folded in _TOOL_TITLES or folded.startswith(_TOOL_TITLE_PREFIXES):
        return None
    return title


def _parse_page(page: Page, number: int) -> ParsedPage:
    # A Page caches its parsed objects until closed, which adds up over a long textbook.
    try:
        return ParsedPage(
            page_number=number, text=join_lines(page.extract_text_lines(return_chars=False))
        )
    finally:
        page.close()


def _is_password_error(exc: Exception) -> bool:
    return isinstance(exc, PdfminerException) and any(
        isinstance(arg, PDFPasswordIncorrect) or arg is PDFPasswordIncorrect for arg in exc.args
    )


def _paragraph_threshold(spacings: Sequence[float], first_line: Mapping[str, Any]) -> float:
    if len(spacings) >= 2:
        return statistics.median(spacings) * _PARAGRAPH_SPACING_FACTOR
    # With a single gap there is no typical spacing to compare with, so line height is used.
    return (float(first_line["bottom"]) - float(first_line["top"])) * _SINGLE_GAP_FACTOR
