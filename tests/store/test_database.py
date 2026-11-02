import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
import sqlite_vec

from docsearch.errors import (
    CorruptIndexError,
    ExtensionLoadError,
    IndexNotFoundError,
    SchemaVersionError,
)
from docsearch.store.database import (
    SCHEMA_VERSION,
    check_extension_support,
    delete_index,
    open_existing,
    open_for_writing,
)


def test_extension_support_is_available_in_the_test_environment() -> None:
    check_extension_support()


def test_extension_failure_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_connection: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("not authorized")

    monkeypatch.setattr(sqlite_vec, "load", fail)

    with pytest.raises(ExtensionLoadError, match="not authorized"):
        check_extension_support()


def test_open_for_writing_creates_schema_in_missing_directory(db_path: Path) -> None:
    connection = open_for_writing(db_path)

    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    connection.close()


def test_reopening_preserves_existing_schema(db_path: Path) -> None:
    open_for_writing(db_path).close()

    connection = open_for_writing(db_path)

    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    connection.close()


def test_open_existing_without_file_does_not_create_one(db_path: Path) -> None:
    with pytest.raises(IndexNotFoundError, match="docsearch ingest"):
        open_existing(db_path)

    assert not db_path.exists()


def test_open_existing_rejects_uninitialized_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.db"
    path.touch()

    with pytest.raises(IndexNotFoundError):
        open_existing(path)


@pytest.mark.parametrize("opener", [open_existing, open_for_writing])
def test_incompatible_schema_version_points_to_rebuild(
    db_path: Path, opener: Callable[[Path], sqlite3.Connection]
) -> None:
    connection = open_for_writing(db_path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()

    with pytest.raises(SchemaVersionError, match="--rebuild"):
        opener(db_path)


@pytest.mark.parametrize("opener", [open_existing, open_for_writing])
def test_file_that_is_not_a_database_points_to_rebuild(
    tmp_path: Path, opener: Callable[[Path], sqlite3.Connection]
) -> None:
    path = tmp_path / "garbage.db"
    path.write_bytes(b"this is not a sqlite database, " * 100)

    with pytest.raises(CorruptIndexError, match="--rebuild"):
        opener(path)


def test_delete_index_removes_database_and_is_idempotent(db_path: Path) -> None:
    open_for_writing(db_path).close()

    delete_index(db_path)
    delete_index(db_path)

    assert list(db_path.parent.iterdir()) == []
