"""Records passed between the store and the rest of the application."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class EmbeddingInfo(_Record):
    """The embedding model an index was built with."""

    model: str
    dimension: int


class ChunkSettings(_Record):
    """The chunk size and overlap an index was built with, in characters."""

    size: int
    overlap: int


class NewPage(_Record):
    """Cleaned text of one page and its printed page number, ready to be stored."""

    page_number: int
    text: str
    label: str | None = None


class PageRecord(_Record):
    """A stored page: its PDF page number, printed page number if known, and text."""

    page_number: int
    label: str | None
    text: str


class NewChunk(_Record):
    """An embedded chunk, ready to be stored."""

    page_number: int
    chunk_index: int
    text: str
    embedding: list[float]


class NewDocument(_Record):
    """Everything stored for one document, written atomically."""

    path: str
    file_name: str
    title: str
    content_hash: str
    page_count: int
    ingested_at: datetime
    pages: list[NewPage]
    chunks: list[NewChunk]


class DocumentRecord(_Record):
    """An indexed document."""

    id: int
    path: str
    file_name: str
    title: str
    content_hash: str
    page_count: int
    chunk_count: int
    ingested_at: datetime


class ChunkRecord(_Record):
    """An indexed chunk together with the document fields needed to cite it."""

    id: int
    document_id: int
    file_path: str
    file_name: str
    title: str
    page_number: int
    page_label: str | None
    chunk_index: int
    text: str


class ScoredChunk(_Record):
    """A chunk returned by a search, with the raw score of that search."""

    chunk: ChunkRecord
    score: float


class IndexStats(_Record):
    """Totals describing the contents of an index."""

    document_count: int
    page_count: int
    chunk_count: int
    embedding: EmbeddingInfo | None
    chunk_settings: ChunkSettings | None
