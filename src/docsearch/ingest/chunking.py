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

# A heading starts a new chunk, so that a passage such as a worked example is not left as
# the tail of a chunk about something else, where it ranks poorly for its own topic. Figure
# and table captions are not headings here, as they belong with the text around them.
# Requiring a capital letter after a section number keeps out table rows and lowercase text
# such as "3.5 volts". "13.15 Lunch" still matches, as it looks just like "13.15 Summary",
# but a false match only ends a chunk early.
_HEADING = re.compile(
    r"(?:[A-Z]|\d{1,2})(?:\.\d{1,2}){1,3}\s+[A-ZÅÄÖ]"
    r"|(?:Example|Exercise|Exempel|Uppgift|Övning)\s+[A-Za-z]?\d+(?:\.\d+)*\b"
)
_HEADING_MAX_CHARS = 100
# A heading ending like a sentence would also be split from its text like one.
_SENTENCE_PUNCTUATION = (".", ":", ",", ";", "?", "!")
# A section shorter than this share of the target size does not end at a heading, because a
# very short chunk carries too little context to be found or understood.
_MIN_SECTION_SHARE = 4


class TextChunk(BaseModel):
    """A piece of a document that is embedded and retrieved as one unit."""

    model_config = ConfigDict(frozen=True)

    page_number: int
    chunk_index: int
    text: str


class _Unit(NamedTuple):
    text: str
    separator: str


class _Paragraph(NamedTuple):
    text: str
    starts_section: bool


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
    A numbered section, example or exercise heading starts a new chunk without overlap,
    unless the text before it is very short, and always stays with the text that follows it.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be positive and overlap in the range [0, chunk_size)")
    min_section_chars = chunk_size // _MIN_SECTION_SHARE
    return [
        chunk
        for section in _sections(text, min_section_chars)
        for chunk in _split_section(section, chunk_size, overlap)
    ]


def is_heading(paragraph: str) -> bool:
    """Return whether a paragraph is a numbered section, example or exercise heading."""
    return (
        "\n" not in paragraph
        and len(paragraph) <= _HEADING_MAX_CHARS
        and not paragraph.endswith(_SENTENCE_PUNCTUATION)
        and _HEADING.match(paragraph) is not None
    )


def _sections(text: str, min_chars: int) -> list[str]:
    """Group paragraphs into sections, starting a new one at each heading."""
    sections: list[list[str]] = [[]]
    section_chars = 0
    for paragraph in _paragraphs(text):
        if paragraph.starts_section and sections[-1] and section_chars >= min_chars:
            sections.append([])
            section_chars = 0
        sections[-1].append(paragraph.text)
        section_chars += len(paragraph.text)
    return [_PARAGRAPH_SEPARATOR.join(section) for section in sections if section]


def _paragraphs(text: str) -> list[_Paragraph]:
    """Split text into paragraphs, joining each run of headings to the paragraph after it.

    A heading kept as a paragraph of its own could be left alone in a chunk, which would
    hold no content yet rank well for the heading's words. A heading with nothing after it
    is kept as ordinary text.
    """
    paragraphs: list[_Paragraph] = []
    headings: list[str] = []
    for raw in _PARAGRAPH_BREAK.split(text.strip()):
        paragraph = raw.strip()
        if not paragraph:
            continue
        if is_heading(paragraph):
            headings.append(paragraph)
            continue
        if headings:
            paragraphs.append(_Paragraph("\n".join([*headings, paragraph]), starts_section=True))
            headings = []
        else:
            paragraphs.append(_Paragraph(paragraph, starts_section=False))
    if headings:
        paragraphs.append(_Paragraph(_PARAGRAPH_SEPARATOR.join(headings), starts_section=False))
    return paragraphs


def _split_section(text: str, chunk_size: int, overlap: int) -> list[str]:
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
