"""PDF parsing with pdfplumber."""

import itertools
import logging
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pdfplumber
from pdfminer.pdfdocument import PDFDocument, PDFNoPageLabels, PDFPasswordIncorrect
from pdfminer.pdfexceptions import PDFException
from pdfplumber.page import Page
from pdfplumber.utils.exceptions import PdfminerException

from docsearch.errors import ParseError
from docsearch.ingest.parsers.base import ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)

# Word gaps scale with the font. pdfplumber's fixed default of 3 points glues together the
# words of papers set in tight small type, which breaks both keyword search and embeddings.
_WORD_GAP_FONT_RATIO = 0.15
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
                labels = embedded_page_labels(pdf.doc, len(pdf.pages))
                pages = [
                    _parse_page(page, number, label)
                    for number, (page, label) in enumerate(
                        zip(pdf.pages, labels, strict=True), start=1
                    )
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


def embedded_page_labels(document: PDFDocument, page_count: int) -> list[str | None]:
    """Return the page labels stored in the PDF, or None for every page if it has none.

    Some producers store labels that only repeat the PDF page numbers. Those say nothing
    about the printed numbers, so they are treated as missing and detection can run instead.
    """
    missing: list[str | None] = [None] * page_count
    # Labels are optional metadata, so a damaged entry must not stop the document from being
    # read. pdfminer only reads the label ranges while iterating, where any error can surface.
    try:
        labels = list(itertools.islice(document.get_page_labels(), page_count))
    except PDFNoPageLabels:
        return missing
    except (PDFException, KeyError, TypeError, ValueError) as exc:
        logger.debug("Ignoring unreadable page labels: %s", exc)
        return missing
    if all(label == str(number) for number, label in enumerate(labels, start=1)):
        return missing
    # Labels end up in citation headers, so stray whitespace and line breaks are collapsed.
    found: list[str | None] = [" ".join(label.split()) or None for label in labels]
    return found + missing[len(found) :]


def usable_title(metadata: Mapping[str, Any] | None) -> str | None:
    """Return the embedded title unless it is empty or an authoring tool's default."""
    title = str((metadata or {}).get("Title") or "").strip()
    folded = title.casefold()
    if not title or folded in _TOOL_TITLES or folded.startswith(_TOOL_TITLE_PREFIXES):
        return None
    return title


def _parse_page(page: Page, number: int, label: str | None) -> ParsedPage:
    # A Page caches its parsed objects until closed, which adds up over a long textbook.
    try:
        return ParsedPage(page_number=number, text=_page_text(page), label=label)
    finally:
        page.close()


def _page_text(page: Page) -> str:
    # The order stored in the file usually follows the columns of a two-column paper, while
    # pdfplumber's default order mixes them by reading straight across the page. The cost is
    # that a file storing its text in some other order is read in that order.
    upright = page.filter(lambda obj: obj.get("upright", True))
    text = join_lines(
        upright.extract_text_lines(
            return_chars=False, use_text_flow=True, x_tolerance_ratio=_WORD_GAP_FONT_RATIO
        )
    )
    parts = [
        text,
        _rotated_text(page, reads_upwards=True),
        _rotated_text(page, reads_upwards=False),
    ]
    return "\n\n".join(part for part in parts if part)


def _rotated_text(page: Page, *, reads_upwards: bool) -> str:
    """Extract sideways text such as margin stamps and chart labels, as one run of words.

    Stored order breaks rotated text into single letters, so positions are used instead. The
    direction must be given, or text reading upwards comes out backwards. Line structure is
    dropped because pdfplumber puts each sideways word on a line of its own.
    """

    def wanted(obj: Mapping[str, Any]) -> bool:
        return not obj.get("upright", True) and (obj["matrix"][1] > 0) == reads_upwards

    if not any(wanted(char) for char in page.chars):
        return ""
    words = page.filter(wanted).extract_words(
        char_dir_rotated="btt" if reads_upwards else "ttb",
        line_dir_rotated="ltr" if reads_upwards else "rtl",
        x_tolerance_ratio=_WORD_GAP_FONT_RATIO,
    )
    return " ".join(str(word["text"]) for word in words)


def _is_password_error(exc: Exception) -> bool:
    return isinstance(exc, PdfminerException) and any(
        isinstance(arg, PDFPasswordIncorrect) or arg is PDFPasswordIncorrect for arg in exc.args
    )


def _paragraph_threshold(spacings: Sequence[float], first_line: Mapping[str, Any]) -> float:
    line_height = float(first_line["bottom"]) - float(first_line["top"])
    # In stored order, a change of column moves upwards and a subscript can be a tiny step.
    # Neither says anything about the normal distance between lines.
    line_steps = [spacing for spacing in spacings if spacing >= line_height / 2]
    if len(line_steps) >= 2:
        return statistics.median(line_steps) * _PARAGRAPH_SPACING_FACTOR
    # Without enough steps there is no typical spacing to compare with, so line height is used.
    return line_height * _SINGLE_GAP_FACTOR
