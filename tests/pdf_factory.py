"""Builds small PDFs at test time so that no binary fixtures are committed."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfgen.canvas import Canvas

FONT_SIZE = 11
LINE_SPACING = 14
PARAGRAPH_SPACING = 30
TOP = 780
LEFT = 72
COLUMN_OFFSET = 240

Paragraph = Sequence[str]
Page = Sequence[Paragraph]
# The page index where a numbering range starts, its style such as "ROMAN_LOWER" or
# "ARABIC", its first number, and optionally a prefix put before every label.
PageLabelRange = tuple[int, str | None, int | None] | tuple[int, str | None, int | None, str | None]


def write_pdf(
    path: Path,
    pages: Sequence[Page],
    *,
    title: str | None = None,
    password: str | None = None,
    page_labels: Sequence[PageLabelRange] = (),
) -> Path:
    """Write a PDF where each page is a list of paragraphs and each paragraph a list of lines."""
    options: dict[str, Any] = {}
    if password is not None:
        options["encrypt"] = StandardEncryption(password)
    canvas = Canvas(str(path), pagesize=A4, **options)
    if title is not None:
        canvas.setTitle(title)
    for label_range in page_labels:
        canvas.addPageLabel(*label_range)
    for page in pages:
        canvas.setFont("Helvetica", FONT_SIZE)
        y = TOP
        for paragraph in page:
            for line in paragraph:
                canvas.drawString(LEFT, y, line)
                y -= LINE_SPACING
            y -= PARAGRAPH_SPACING - LINE_SPACING
        canvas.showPage()
    canvas.save()
    return path


def prose_pages(count: int = 3) -> list[Page]:
    """Return pages with enough paragraphs of text to count as prose, not slides."""
    return [
        [
            [
                f"Section {number * 3} opens with a discussion of relational databases and",
                "explains how normal forms reduce redundancy in stored tables.",
            ],
            [
                f"The second paragraph on page {number} covers transactions, which",
                "keep the data consistent when several clients write at once.",
            ],
            [
                "Indexes speed up reads at the cost of slower writes, so choosing",
                "them well requires knowing which queries the application runs.",
            ],
            [
                "Query planners estimate the cost of alternative plans from",
                "statistics about the distribution of values in each column.",
            ],
            [
                "Recovery relies on a write-ahead log, which guarantees that",
                f"work committed in section {number * 3} survives a crash of the server.",
            ],
        ]
        for number in range(1, count + 1)
    ]


def slide_pages(count: int = 6) -> list[Page]:
    """Return short pages resembling a lecture slide deck."""
    return [
        [[f"Lecture slide {number}"], [f"Pipelining stage {number}"]]
        for number in range(1, count + 1)
    ]


def pages_with_header_and_footer(count: int = 5) -> list[Page]:
    """Return pages whose first and last lines repeat, as running headers and footers do."""
    return [
        [
            ["Database Systems - Course Compendium"],
            [
                f"Unique body text number {number} about query planning and indexes,",
                f"which is long enough, as case {number} shows, to look like running prose.",
            ],
            [f"Department of Computer Science - {number}"],
        ]
        for number in range(1, count + 1)
    ]


def write_two_column_pdf(path: Path, left: Sequence[str], right: Sequence[str]) -> Path:
    """Write a page with two columns side by side, stored in reading order."""
    canvas = Canvas(str(path), pagesize=A4)
    canvas.setFont("Helvetica", FONT_SIZE)
    for x, lines in ((LEFT, left), (LEFT + COLUMN_OFFSET, right)):
        for number, line in enumerate(lines):
            canvas.drawString(x, TOP - number * LINE_SPACING, line)
    canvas.showPage()
    canvas.save()
    return path


def write_tightly_spaced_pdf(path: Path, words: Sequence[str], gap: float = 2.2) -> Path:
    """Write one line of words separated by a gap narrower than a normal space."""
    canvas = Canvas(str(path), pagesize=A4)
    canvas.setFont("Helvetica", FONT_SIZE)
    x: float = LEFT
    for word in words:
        canvas.drawString(x, TOP, word)
        x += canvas.stringWidth(word, "Helvetica", FONT_SIZE) + gap
    canvas.showPage()
    canvas.save()
    return path


def write_letter_spaced_pdf(path: Path, word: str, char_space: float) -> Path:
    """Write one word with extra space between its letters, as tracked type has."""
    canvas = Canvas(str(path), pagesize=A4)
    text = canvas.beginText(LEFT, TOP)
    text.setFont("Helvetica", FONT_SIZE)
    text.setCharSpace(char_space)
    text.textOut(word)
    canvas.drawText(text)
    canvas.showPage()
    canvas.save()
    return path


def write_pdf_with_rotated_stamp(
    path: Path, lines: Sequence[str], stamp: str, angle: int = 90
) -> Path:
    """Write upright lines and a sideways margin stamp, as arXiv papers have."""
    canvas = Canvas(str(path), pagesize=A4)
    canvas.setFont("Helvetica", FONT_SIZE)
    for number, line in enumerate(lines):
        canvas.drawString(LEFT, TOP - number * LINE_SPACING, line)
    canvas.saveState()
    canvas.translate(30, 300)
    canvas.rotate(angle)
    canvas.drawString(0, 0, stamp)
    canvas.restoreState()
    canvas.showPage()
    canvas.save()
    return path
