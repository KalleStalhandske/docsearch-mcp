"""Finding documents on disk and hashing their content."""

import hashlib
from collections.abc import Collection
from pathlib import Path

from docsearch.errors import IngestPathError

_HASH_CHUNK_BYTES = 1024 * 1024


def resolve_root(root: Path) -> Path:
    """Return the absolute form of an ingest path, keeping the name of a symlinked file.

    A directory walk reports a symlink under its own name, so a file given directly must
    do the same. Otherwise one file could end up indexed under two identities.
    """
    expanded = root.expanduser()
    return expanded.parent.resolve() / expanded.name if expanded.is_file() else expanded.resolve()


def discover_files(root: Path, extensions: Collection[str]) -> list[Path]:
    """Return the supported files at a path, searching directories recursively.

    A path whose type cannot be determined is included, so that the failure is reported
    for that one file when it is read.
    """
    try:
        resolved = resolve_root(root)
        if not resolved.exists():
            raise IngestPathError(f"Path does not exist: {root}")
        is_single_file = resolved.is_file()
    except OSError as exc:
        raise IngestPathError(f"Cannot access {root}: {exc}") from exc
    if is_single_file:
        if resolved.suffix.lower() not in extensions:
            supported = ", ".join(sorted(extensions))
            raise IngestPathError(f"Unsupported file type: {root} (supported: {supported})")
        return [resolved]
    return sorted(
        path
        for path in resolved.rglob("*")
        if path.suffix.lower() in extensions and _is_file_or_unknown(path)
    )


def _is_file_or_unknown(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return True


def hash_file(path: Path) -> str:
    """Return the SHA-256 of a file, read incrementally because textbooks can be large."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(_HASH_CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()
