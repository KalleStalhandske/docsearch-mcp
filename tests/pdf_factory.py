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

Paragraph = Sequence[str]
Page = Sequence[Paragraph]


def write_pdf(
    path: Path,
    pages: Sequence[Page],
    *,
    title: str | None = None,
    password: str | None = None,
) -> Path:
    """Write a PDF where each page is a list of paragraphs and each paragraph a list of lines."""
    options: dict[str, Any] = {}
    if password is not None:
        options["encrypt"] = StandardEncryption(password)
    canvas = Canvas(str(path), pagesize=A4, **options)
    if title is not None:
        canvas.setTitle(title)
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
