"""Pure functions that split cleaned pages into overlapping chunks."""

import re
import statistics
from collections.abc import Sequence
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from docsearch.ingest.parsers.base import ParsedPage

# Lecture slides rarely hold more text than this, while textbook pages hold several
# times as much, so the median separates the two kinds of document well.
_SLIDE_MAX_MEDIAN_CHARS = 500
_SLIDE_MAX_CHUNK_FACTOR = 2
# Slide pages stay whole only below this. Embedding models with a 512-token limit truncate
# at roughly 2200 characters of mixed Swedish and English prose.
_SLIDE_MAX_CHARS = 2000

_PARAGRAPH_SEPARATOR = "\n\n"
_SENTENCE_SEPARATOR = " "

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")


class TextChunk(BaseModel):
    """A piece of a document that is embedded and retrieved as one unit."""

    model_config = ConfigDict(frozen=True)

    page_number: int
    chunk_index: int
    text: str


class _Unit(NamedTuple):
    text: str
    separator: str


def is_slide_document(pages: Sequence[ParsedPage]) -> bool:
    """Return whether a document looks like slides: little text on a typical page."""
    lengths = [len(text) for text in (page.text.strip() for page in pages) if text]
    return bool(lengths) and statistics.median(lengths) <= _SLIDE_MAX_MEDIAN_CHARS


def chunk_document(pages: Sequence[ParsedPage], chunk_size: int, overlap: int) -> list[TextChunk]:
    """Split a document into chunks numbered in reading order.

    Chunks never cross a page boundary, so every chunk has one exact page to cite.
    """
    whole_page_limit = 0
    if is_slide_document(pages):
        whole_page_limit = min(chunk_size * _SLIDE_MAX_CHUNK_FACTOR, _SLIDE_MAX_CHARS)
    chunks: list[TextChunk] = []
    for page in pages:
        text = page.text.strip()
        if not text:
            continue
        texts = [text] if len(text) <= whole_page_limit else split_text(text, chunk_size, overlap)
        chunks.extend(
            TextChunk(page_number=page.page_number, chunk_index=index, text=piece)
            for index, piece in enumerate(texts, start=len(chunks))
        )
    return chunks


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most chunk_size characters.

    Text is divided at paragraph boundaries where possible, then at sentence ends, and
    finally at whitespace. Each chunk after the first starts with up to overlap
    characters from the end of the previous one, starting at a word boundary. A paragraph
    that nearly fills a chunk by itself leaves less room, so its overlap can be shorter.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be positive and overlap in the range [0, chunk_size)")
    chunks: list[str] = []
    current = ""
    for unit in _split_units(text, chunk_size, _piece_limit(chunk_size, overlap)):
        candidate = f"{current}{unit.separator}{unit.text}" if current else unit.text
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        room = chunk_size - len(unit.text) - len(_SENTENCE_SEPARATOR)
        tail = _tail(current, min(overlap, room))
        current = f"{tail}{_SENTENCE_SEPARATOR}{unit.text}" if tail else unit.text
    if current:
        chunks.append(current)
    return chunks


def _piece_limit(chunk_size: int, overlap: int) -> int:
    if overlap == 0:
        return chunk_size
    # Pieces cut from a longer text must leave room for the overlap and its separator,
    # or the hard cuts where overlap matters most would get none. The floor keeps
    # progress reasonable when the overlap is nearly as large as the chunk.
    return max(chunk_size - overlap - len(_SENTENCE_SEPARATOR), chunk_size // 2, 1)


def _split_units(text: str, chunk_size: int, piece_limit: int) -> list[_Unit]:
    units: list[_Unit] = []
    for paragraph in _PARAGRAPH_BREAK.split(text.strip()):
        pieces = [paragraph.strip()]
        if len(pieces[0]) > chunk_size:
            pieces = _split_long_paragraph(pieces[0], piece_limit)
        units.extend(
            _Unit(piece, _PARAGRAPH_SEPARATOR if index == 0 else _SENTENCE_SEPARATOR)
            for index, piece in enumerate(pieces)
            if piece
        )
    return units


def _split_long_paragraph(paragraph: str, limit: int) -> list[str]:
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        if len(sentence) <= limit:
            pieces.append(sentence)
        else:
            pieces.extend(_split_long_sentence(sentence, limit))
    return pieces


def _split_long_sentence(sentence: str, limit: int) -> list[str]:
    pieces: list[str] = []
    remaining = sentence
    while len(remaining) > limit:
        cut = _cut_position(remaining, limit)
        pieces.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    pieces.append(remaining)
    return pieces


def _cut_position(text: str, limit: int) -> int:
    # A line break close to the limit keeps table rows and list items intact.
    line_break = text.rfind("\n", 0, limit + 1)
    if line_break > limit // 2:
        return line_break
    space = text.rfind(" ", 0, limit + 1)
    if space > 0:
        return space
    # Without whitespace, as in a long URL, a hard cut is the only option.
    return line_break if line_break > 0 else limit


def _tail(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    tail = text[-limit:]
    boundary = re.search(r"\s", tail)
    return tail[boundary.end() :].lstrip() if boundary else ""
