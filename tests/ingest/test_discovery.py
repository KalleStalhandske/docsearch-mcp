import hashlib
from pathlib import Path

import pytest

from docsearch.errors import IngestPathError
from docsearch.ingest.discovery import discover_files, hash_file

PDF_ONLY = frozenset({".pdf"})


def test_directories_are_searched_recursively_and_sorted(tmp_path: Path) -> None:
    (tmp_path / "sub" / "deep").mkdir(parents=True)
    for name in ("b.pdf", "a.PDF", "sub/deep/c.pdf", "notes.txt"):
        (tmp_path / name).touch()

    found = discover_files(tmp_path, PDF_ONLY)

    assert [path.relative_to(tmp_path).as_posix() for path in found] == [
        "a.PDF",
        "b.pdf",
        "sub/deep/c.pdf",
    ]


def test_single_file_is_returned_as_an_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.pdf").touch()
    monkeypatch.chdir(tmp_path)

    assert discover_files(Path("a.pdf"), PDF_ONLY) == [tmp_path / "a.pdf"]


def test_missing_path_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(IngestPathError, match="does not exist"):
        discover_files(tmp_path / "missing", PDF_ONLY)


def test_unsupported_single_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").touch()

    with pytest.raises(IngestPathError, match=r"Unsupported.*\.pdf"):
        discover_files(tmp_path / "notes.txt", PDF_ONLY)


def test_directory_without_documents_is_empty(tmp_path: Path) -> None:
    assert discover_files(tmp_path, PDF_ONLY) == []


def test_hash_matches_sha256_of_content(tmp_path: Path) -> None:
    path = tmp_path / "file.pdf"
    path.write_bytes(b"content")

    assert hash_file(path) == hashlib.sha256(b"content").hexdigest()


def test_symlinked_file_has_the_same_identity_by_either_route(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere" / "real.pdf"
    target.parent.mkdir()
    target.touch()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "link.pdf").symlink_to(target)

    assert discover_files(docs, PDF_ONLY) == discover_files(docs / "link.pdf", PDF_ONLY)
    assert discover_files(docs, PDF_ONLY) == [docs / "link.pdf"]


def test_extension_of_a_symlink_is_what_counts(tmp_path: Path) -> None:
    target = tmp_path / "real.bin"
    target.touch()
    (tmp_path / "link.pdf").symlink_to(target)

    assert discover_files(tmp_path / "link.pdf", PDF_ONLY) == [tmp_path / "link.pdf"]


def test_inaccessible_entry_is_kept_so_its_failure_gets_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "locked.pdf").touch()
    real_is_file = Path.is_file

    def is_file(path: Path) -> bool:
        if path.name == "locked.pdf":
            raise PermissionError("denied")
        return real_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)

    assert discover_files(tmp_path, PDF_ONLY) == [tmp_path / "locked.pdf"]


def test_inaccessible_root_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(_path: Path) -> bool:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "is_file", denied)

    with pytest.raises(IngestPathError, match="Cannot access"):
        discover_files(tmp_path, PDF_ONLY)
