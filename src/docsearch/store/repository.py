"""All queries against the index."""

import sqlite3
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any

import sqlite_vec

from docsearch.errors import (
    AmbiguousDocumentError,
    ChunkSettingsMismatchError,
    DocumentNotFoundError,
    ModelMismatchError,
)
from docsearch.store.database import create_vector_table
from docsearch.store.models import (
    ChunkRecord,
    ChunkSettings,
    DocumentRecord,
    EmbeddingInfo,
    IndexStats,
    NewDocument,
    PageRecord,
    ScoredChunk,
)

_META_MODEL = "embedding_model"
_META_DIMENSION = "embedding_dim"
_META_CHUNK_SIZE = "chunk_size"
_META_CHUNK_OVERLAP = "chunk_overlap"

_CHUNK_COLUMNS = """
    c.id AS id,
    c.document_id AS document_id,
    d.path AS file_path,
    d.file_name AS file_name,
    d.title AS title,
    c.page_number AS page_number,
    p.label AS page_label,
    c.chunk_index AS chunk_index,
    c.text AS text
"""

# Every chunk has a stored page, because a page with a chunk has text. The join is still an
# outer one so that a missing page could never hide a search result.
_CHUNK_PAGE_JOIN = """
    LEFT JOIN pages p ON p.document_id = c.document_id AND p.page_number = c.page_number
"""

_DOCUMENT_QUERY = """
    SELECT d.id, d.path, d.file_name, d.title, d.content_hash, d.page_count, d.ingested_at,
           (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count
    FROM documents d
"""


class Repository:
    """Reads and writes documents, pages and chunks on one connection."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def get_embedding_info(self) -> EmbeddingInfo | None:
        """Return the embedding model recorded in the index, if any."""
        values = self._get_meta(_META_MODEL, _META_DIMENSION)
        if len(values) < 2:
            return None
        return EmbeddingInfo(model=values[_META_MODEL], dimension=int(values[_META_DIMENSION]))

    def set_embedding_info(self, info: EmbeddingInfo) -> None:
        """Record the embedding model and create the matching vector table.

        Raises ModelMismatchError if the index was built with a different model, since
        mixing vectors from two models would silently produce meaningless rankings.
        """
        existing = self.get_embedding_info()
        same_model = (
            existing is not None
            and existing.model.casefold() == info.model.casefold()
            and existing.dimension == info.dimension
        )
        if existing is not None and not same_model:
            raise ModelMismatchError(existing.model, existing.dimension, info.model)
        with self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [(_META_MODEL, info.model), (_META_DIMENSION, str(info.dimension))],
            )
            create_vector_table(self._connection, info.dimension)

    def get_chunk_settings(self) -> ChunkSettings | None:
        """Return the chunk settings recorded in the index, if any."""
        values = self._get_meta(_META_CHUNK_SIZE, _META_CHUNK_OVERLAP)
        if len(values) < 2:
            return None
        return ChunkSettings(
            size=int(values[_META_CHUNK_SIZE]), overlap=int(values[_META_CHUNK_OVERLAP])
        )

    def set_chunk_settings(self, settings: ChunkSettings) -> None:
        """Record the chunk settings, or check them against those already recorded.

        Raises ChunkSettingsMismatchError if they differ, since an index whose documents
        were chunked differently would rank them inconsistently. An index built before the
        settings were recorded has none, so it takes the current ones.
        """
        existing = self.get_chunk_settings()
        if existing is not None and existing != settings:
            raise ChunkSettingsMismatchError(
                existing.size, existing.overlap, settings.size, settings.overlap
            )
        with self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [
                    (_META_CHUNK_SIZE, str(settings.size)),
                    (_META_CHUNK_OVERLAP, str(settings.overlap)),
                ],
            )

    def get_document_by_path(self, path: str) -> DocumentRecord | None:
        """Return the document stored for an absolute file path, if any."""
        row = self._connection.execute(f"{_DOCUMENT_QUERY} WHERE d.path = ?", (path,)).fetchone()
        return _document_from_row(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        """Return all indexed documents ordered by file name."""
        rows = self._connection.execute(f"{_DOCUMENT_QUERY} ORDER BY d.file_name, d.id").fetchall()
        return [_document_from_row(row) for row in rows]

    def find_documents(self, reference: str) -> list[DocumentRecord]:
        """Return the document with this id, or those whose name or title contains the text."""
        needle = reference.strip().casefold()
        if not needle:
            return []
        documents = self.list_documents()
        by_id = [document for document in documents if str(document.id) == needle]
        if by_id:
            return by_id
        # Matching happens in Python because SQLite's LIKE only folds ASCII case,
        # which would miss Swedish letters.
        return [
            document
            for document in documents
            if needle in document.file_name.casefold() or needle in document.title.casefold()
        ]

    def resolve_document(self, reference: str) -> DocumentRecord:
        """Resolve an id, a file name or part of a name to exactly one document."""
        exact = [
            document
            for document in self.list_documents()
            if reference in (str(document.id), document.file_name, document.path)
        ]
        candidates = exact or self.find_documents(reference)
        if not candidates:
            raise DocumentNotFoundError(
                f"No indexed document matches '{reference}'. Use list_documents to see them."
            )
        if len(candidates) > 1:
            names = ", ".join(f"{doc.id}: {doc.path}" for doc in candidates)
            raise AmbiguousDocumentError(
                f"'{reference}' matches several documents ({names}). Use a document id."
            )
        return candidates[0]

    def save_document(self, document: NewDocument) -> int:
        """Store a document, replacing any previous version at the same path."""
        with self._connection:
            self._delete_by_path(document.path)
            cursor = self._connection.execute(
                "INSERT INTO documents "
                "(path, file_name, title, content_hash, page_count, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    document.path,
                    document.file_name,
                    document.title,
                    document.content_hash,
                    document.page_count,
                    document.ingested_at.isoformat(),
                ),
            )
            document_id = cursor.lastrowid
            if document_id is None:
                raise sqlite3.DatabaseError("INSERT did not produce a document id")
            self._connection.executemany(
                "INSERT INTO pages (document_id, page_number, label, text) VALUES (?, ?, ?, ?)",
                [(document_id, page.page_number, page.label, page.text) for page in document.pages],
            )
            for chunk in document.chunks:
                cursor = self._connection.execute(
                    "INSERT INTO chunks (document_id, page_number, chunk_index, text) "
                    "VALUES (?, ?, ?, ?)",
                    (document_id, chunk.page_number, chunk.chunk_index, chunk.text),
                )
                self._connection.execute(
                    "INSERT INTO chunks_vec (chunk_id, document_id, embedding) VALUES (?, ?, ?)",
                    (cursor.lastrowid, document_id, sqlite_vec.serialize_float32(chunk.embedding)),
                )
        return document_id

    def delete_document(self, path: str) -> None:
        """Remove a document and everything stored for it."""
        with self._connection:
            self._delete_by_path(path)

    def get_page(self, document_id: int, page_number: int) -> PageRecord | None:
        """Return a page with its cleaned text, or None if it has no stored text."""
        row = self._connection.execute(
            "SELECT page_number, label, text FROM pages WHERE document_id = ? AND page_number = ?",
            (document_id, page_number),
        ).fetchone()
        return PageRecord(**dict(row)) if row else None

    def search_keyword(
        self, match_expression: str, k: int, document_ids: Collection[int] | None = None
    ) -> list[ScoredChunk]:
        """Run an FTS5 MATCH expression, returning chunks by descending BM25 relevance."""
        if document_ids is not None and not document_ids:
            return []
        document_clause, document_params = _document_filter("c.document_id", document_ids)
        # FTS5's bm25() is smaller for better matches, so it is negated to give a
        # score where larger is better, like every other search.
        rows = self._connection.execute(
            f"""
            SELECT {_CHUNK_COLUMNS}, -bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN documents d ON d.id = c.document_id
            {_CHUNK_PAGE_JOIN}
            WHERE chunks_fts MATCH ? {document_clause}
            ORDER BY score DESC, c.id
            LIMIT ?
            """,
            (match_expression, *document_params, k),
        ).fetchall()
        return [_scored_chunk_from_row(row) for row in rows]

    def search_vector(
        self, embedding: Sequence[float], k: int, document_ids: Collection[int] | None = None
    ) -> list[ScoredChunk]:
        """Return the nearest chunks by descending cosine similarity."""
        if not self._has_vector_table() or (document_ids is not None and not document_ids):
            return []
        document_clause, document_params = _document_filter("v.document_id", document_ids)
        rows = self._connection.execute(
            f"""
            SELECT {_CHUNK_COLUMNS}, 1.0 - v.distance AS score
            FROM chunks_vec v
            JOIN chunks c ON c.id = v.chunk_id
            JOIN documents d ON d.id = c.document_id
            {_CHUNK_PAGE_JOIN}
            WHERE v.embedding MATCH ? AND v.k = ? {document_clause}
            ORDER BY v.distance, c.id
            """,
            (sqlite_vec.serialize_float32(list(embedding)), k, *document_params),
        ).fetchall()
        return [_scored_chunk_from_row(row) for row in rows]

    def get_stats(self) -> IndexStats:
        """Return totals for the whole index."""
        row = self._connection.execute(
            """
            SELECT (SELECT COUNT(*) FROM documents) AS document_count,
                   (SELECT COALESCE(SUM(page_count), 0) FROM documents) AS page_count,
                   (SELECT COUNT(*) FROM chunks) AS chunk_count
            """
        ).fetchone()
        return IndexStats(
            document_count=row["document_count"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            embedding=self.get_embedding_info(),
            chunk_settings=self.get_chunk_settings(),
        )

    def _delete_by_path(self, path: str) -> None:
        # chunks_vec is a virtual table, so foreign keys cannot cascade into it.
        if self._has_vector_table():
            self._connection.execute(
                "DELETE FROM chunks_vec WHERE chunk_id IN ("
                "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE d.path = ?)",
                (path,),
            )
        self._connection.execute("DELETE FROM documents WHERE path = ?", (path,))

    def _get_meta(self, *keys: str) -> dict[str, str]:
        placeholders = ", ".join("?" for _ in keys)
        rows = self._connection.execute(
            f"SELECT key, value FROM meta WHERE key IN ({placeholders})", keys
        ).fetchall()
        return {row["key"]: row["value"] for row in rows}

    def _has_vector_table(self) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks_vec'"
        ).fetchone()
        return row is not None


def _document_filter(column: str, document_ids: Collection[int] | None) -> tuple[str, list[int]]:
    if document_ids is None:
        return "", []
    placeholders = ", ".join("?" for _ in document_ids)
    return f"AND {column} IN ({placeholders})", list(document_ids)


def _document_from_row(row: sqlite3.Row) -> DocumentRecord:
    fields: dict[str, Any] = dict(row)
    fields["ingested_at"] = datetime.fromisoformat(fields["ingested_at"])
    return DocumentRecord(**fields)


def _scored_chunk_from_row(row: sqlite3.Row) -> ScoredChunk:
    fields: dict[str, Any] = dict(row)
    score = float(fields.pop("score"))
    return ScoredChunk(chunk=ChunkRecord(**fields), score=score)
