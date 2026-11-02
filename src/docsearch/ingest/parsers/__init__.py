"""Document parsers, registered in one place."""

from pathlib import Path

from docsearch.ingest.parsers.base import Parser
from docsearch.ingest.parsers.pdf import PdfParser

PARSERS: tuple[Parser, ...] = (PdfParser(),)


def supported_extensions() -> frozenset[str]:
    """Return every file extension that has a parser."""
    return frozenset().union(*(parser.extensions for parser in PARSERS))


def parser_for(path: Path) -> Parser | None:
    """Return the parser for a file, or None if its format is not supported."""
    extension = path.suffix.lower()
    return next((parser for parser in PARSERS if extension in parser.extensions), None)
