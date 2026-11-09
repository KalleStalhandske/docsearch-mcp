"""The protocol every document format implements."""

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class ParsedPage(BaseModel):
    """Raw text of one page; paragraphs are separated by blank lines.

    The label is the page number printed in the document, such as ``xiii`` or ``321``,
    when it is known.
    """

    model_config = ConfigDict(frozen=True)

    page_number: int
    text: str
    label: str | None = None


class ParsedDocument(BaseModel):
    """The pages of a document and its embedded title, if it has a usable one."""

    model_config = ConfigDict(frozen=True)

    title: str | None
    pages: list[ParsedPage]


class Parser(Protocol):
    """Turns a file into pages of text."""

    @property
    def extensions(self) -> frozenset[str]:
        """Lowercase file extensions this parser handles, including the dot."""
        ...

    def parse(self, path: Path) -> ParsedDocument:
        """Extract the document, raising ParseError if the file cannot be read."""
        ...
