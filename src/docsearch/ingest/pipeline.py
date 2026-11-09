"""Orchestrates discover, parse, clean, chunk, embed and store."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from docsearch.embedding.embedder import Embedder
from docsearch.errors import ParseError
from docsearch.ingest.chunking import chunk_document
from docsearch.ingest.cleaning import clean_pages
from docsearch.ingest.discovery import discover_files, hash_file, resolve_root
from docsearch.ingest.parsers import parser_for, supported_extensions
from docsearch.ingest.parsers.base import ParsedPage
from docsearch.store.models import ChunkSettings, EmbeddingInfo, NewChunk, NewDocument, NewPage
from docsearch.store.repository import Repository

ProgressCallback = Callable[[str], None]


class FailedDocument(BaseModel):
    """A file that could not be ingested, and why."""

    model_config = ConfigDict(frozen=True)

    path: str
    reason: str


class IngestOptions(BaseModel):
    """How one ingestion run should behave."""

    model_config = ConfigDict(frozen=True)

    chunk_size: int
    chunk_overlap: int
    prune: bool = False


class IngestSummary(BaseModel):
    """What one ingestion run did."""

    added: int = 0
    updated: int = 0
    skipped: int = 0
    removed: int = 0
    chunks_created: int = 0
    scanned: list[str] = []
    failed: list[FailedDocument] = []


def ingest(
    root: Path,
    repository: Repository,
    embedder: Embedder,
    options: IngestOptions,
    progress: ProgressCallback | None = None,
) -> IngestSummary:
    """Bring the index up to date with the documents at a path.

    One file failing to parse does not stop the run. Failures of the embedder or the
    database do, because they would affect every remaining file.
    """
    report = progress or _ignore_progress
    files = discover_files(root, supported_extensions())
    repository.set_embedding_info(
        EmbeddingInfo(model=embedder.model_name, dimension=embedder.dimension)
    )
    repository.set_chunk_settings(
        ChunkSettings(size=options.chunk_size, overlap=options.chunk_overlap)
    )
    summary = IngestSummary()
    for position, path in enumerate(files, start=1):
        outcome = _ingest_file(path, repository, embedder, options, summary)
        report(f"[{position}/{len(files)}] {path.name}: {outcome}")
    if options.prune:
        _prune(root, files, repository, summary, report)
    return summary


def _ignore_progress(_message: str) -> None:
    return None


def _ingest_file(
    path: Path,
    repository: Repository,
    embedder: Embedder,
    options: IngestOptions,
    summary: IngestSummary,
) -> str:
    parser = parser_for(path)
    assert parser is not None, "discover_files only returns files that have a parser"
    try:
        content_hash = hash_file(path)
        existing = repository.get_document_by_path(str(path))
        if existing is not None and existing.content_hash == content_hash:
            summary.skipped += 1
            if existing.chunk_count == 0:
                summary.scanned.append(str(path))
            return "unchanged"
        parsed = parser.parse(path)
    except (OSError, ParseError) as exc:
        summary.failed.append(FailedDocument(path=str(path), reason=str(exc)))
        return f"failed ({exc})"

    pages = clean_pages(parsed.pages)
    chunks = chunk_document(pages, options.chunk_size, options.chunk_overlap)
    if existing is not None and existing.chunk_count > 0 and not chunks:
        # A partly synced file can still open but have no text. Keeping the old version
        # is safer than silently making a searchable document disappear.
        reason = "the new version has no extractable text, so the previous one was kept"
        summary.failed.append(FailedDocument(path=str(path), reason=reason))
        return f"failed ({reason})"
    embeddings = embedder.embed_passages([chunk.text for chunk in chunks])
    repository.save_document(
        NewDocument(
            path=str(path),
            file_name=path.name,
            title=parsed.title or path.stem,
            content_hash=content_hash,
            page_count=len(pages),
            ingested_at=datetime.now(UTC),
            pages=_pages_with_text(pages),
            chunks=[
                NewChunk(
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    embedding=embedding,
                )
                for chunk, embedding in zip(chunks, embeddings, strict=True)
            ],
        )
    )
    return _record_saved(path, existing is not None, len(chunks), summary)


def _pages_with_text(pages: list[ParsedPage]) -> list[NewPage]:
    return [
        NewPage(page_number=page.page_number, text=page.text, label=page.label)
        for page in pages
        if page.text
    ]


def _record_saved(path: Path, replaced: bool, chunk_count: int, summary: IngestSummary) -> str:
    if replaced:
        summary.updated += 1
    else:
        summary.added += 1
    summary.chunks_created += chunk_count
    if chunk_count == 0:
        summary.scanned.append(str(path))
        return "no extractable text, probably scanned"
    return f"{'updated' if replaced else 'added'}, {chunk_count} chunks"


def _prune(
    root: Path,
    files: list[Path],
    repository: Repository,
    summary: IngestSummary,
    report: ProgressCallback,
) -> None:
    # A drive that is not mounted looks like an empty directory, which must not be
    # mistaken for every document having been deleted.
    if not files:
        report(f"No documents found under {root}, so nothing was pruned.")
        return
    resolved_root = resolve_root(root)
    for document in repository.list_documents():
        path = Path(document.path)
        if not path.is_relative_to(resolved_root):
            continue
        try:
            path.stat()
        except (FileNotFoundError, NotADirectoryError):
            repository.delete_document(document.path)
            summary.removed += 1
            report(f"Removed {document.path}")
        except OSError as exc:
            # Only a file known to be gone may be removed. A permission or I/O error says
            # nothing about whether it still exists.
            report(f"Kept {document.path}, which could not be checked: {exc}")
