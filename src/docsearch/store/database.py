"""Connections, extension loading and schema management for the SQLite index."""

import sqlite3
from pathlib import Path

import sqlite_vec

from docsearch.errors import (
    CorruptIndexError,
    ExtensionLoadError,
    IndexNotFoundError,
    SchemaVersionError,
)

SCHEMA_VERSION = 2

_BUSY_TIMEOUT_MS = 5000

# unicode61 strips diacritics by default, which would merge distinct Swedish words
# such as "får" and "far", so diacritic removal is turned off.
_SCHEMA = """
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- AUTOINCREMENT stops a deleted document's id from being reused, since clients can
-- hold on to ids and a stale one must not resolve to a different document.
CREATE TABLE documents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    path         TEXT NOT NULL UNIQUE,
    file_name    TEXT NOT NULL,
    title        TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    page_count   INTEGER NOT NULL,
    ingested_at  TEXT NOT NULL
);

CREATE TABLE pages (
    document_id INTEGER NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    label       TEXT,
    text        TEXT NOT NULL,
    PRIMARY KEY (document_id, page_number)
);

CREATE TABLE chunks (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    UNIQUE (document_id, chunk_index)
);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    content = 'chunks',
    content_rowid = 'id',
    tokenize = 'unicode61 remove_diacritics 0'
);

CREATE TRIGGER chunks_after_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER chunks_after_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


def check_extension_support() -> None:
    """Fail with a clear message if this Python build cannot load sqlite-vec."""
    connection = sqlite3.connect(":memory:")
    try:
        _load_vector_extension(connection)
    finally:
        connection.close()


def open_for_writing(db_path: Path) -> sqlite3.Connection:
    """Open the index, creating it if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = _connect(db_path)
    try:
        version = _schema_version(connection)
        # WAL lets a running MCP server keep reading while documents are being ingested.
        connection.execute("PRAGMA journal_mode = WAL")
        if version == 0:
            connection.executescript(
                f"BEGIN;\n{_SCHEMA}\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;"
            )
        _require_current_schema(connection)
    except BaseException:
        connection.close()
        raise
    return connection


def open_existing(db_path: Path) -> sqlite3.Connection:
    """Open an existing index, raising if it has not been created yet."""
    if not db_path.exists():
        raise IndexNotFoundError(db_path)
    connection = _connect(db_path)
    try:
        if _schema_version(connection) == 0:
            raise IndexNotFoundError(db_path)
        _require_current_schema(connection)
    except BaseException:
        connection.close()
        raise
    return connection


def create_vector_table(connection: sqlite3.Connection, dimension: int) -> None:
    """Create the vector table, whose column type depends on the embedding dimension."""
    # A vec0 metadata column applies the document filter during the nearest-neighbour
    # search. Filtering afterwards could return fewer than k results.
    connection.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
        "chunk_id INTEGER PRIMARY KEY, "
        "document_id INTEGER, "
        f"embedding FLOAT[{int(dimension)}] distance_metric=cosine)"
    )


def delete_index(db_path: Path) -> None:
    """Remove the index and its write-ahead log files."""
    for suffix in ("", "-wal", "-shm"):
        db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    try:
        _load_vector_extension(connection)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    except BaseException:
        connection.close()
        raise
    return connection


def _load_vector_extension(connection: sqlite3.Connection) -> None:
    try:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
    except (AttributeError, sqlite3.Error) as exc:
        raise ExtensionLoadError(
            "Could not load the sqlite-vec extension. This Python build may not support "
            "SQLite extensions; a Python installed with `uv python install` does. "
            f"Details: {exc}"
        ) from exc


def _schema_version(connection: sqlite3.Connection) -> int:
    try:
        version: int = connection.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.OperationalError:
        raise
    except sqlite3.DatabaseError as exc:
        raise CorruptIndexError(
            f"The index file is not a valid database ({exc}). "
            "Re-ingest with `docsearch ingest <path> --rebuild`."
        ) from exc
    return version


def _require_current_schema(connection: sqlite3.Connection) -> None:
    version = _schema_version(connection)
    if version != SCHEMA_VERSION:
        raise SchemaVersionError(
            f"The index uses schema version {version}, but this version of docsearch "
            f"expects {SCHEMA_VERSION}. Re-ingest with `docsearch ingest <path> --rebuild`."
        )
