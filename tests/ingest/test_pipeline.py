from pathlib import Path

import pytest

from docsearch.errors import (
    ChunkSettingsMismatchError,
    IngestPathError,
    ModelMismatchError,
    ModelUnavailableError,
)
from docsearch.ingest.pipeline import IngestOptions, IngestSummary, ingest
from docsearch.store.repository import Repository
from tests.fakes import FAKE_DIMENSION, FAKE_MODEL, FakeEmbedder
from tests.pdf_factory import prose_pages, slide_pages, write_pdf


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    directory = tmp_path / "docs"
    directory.mkdir()
    return directory


def options(*, prune: bool = False) -> IngestOptions:
    return IngestOptions(chunk_size=300, chunk_overlap=30, prune=prune)


def run(
    root: Path, repository: Repository, embedder: FakeEmbedder | None = None, *, prune: bool = False
) -> IngestSummary:
    return ingest(root, repository, embedder or FakeEmbedder(), options(prune=prune))


def test_new_documents_are_added(docs: Path, blank_repository: Repository) -> None:
    write_pdf(docs / "prose.pdf", prose_pages(3), title="Database Systems")
    write_pdf(docs / "slides.pdf", slide_pages(6))

    summary = run(docs, blank_repository)

    assert summary.added == 2
    assert summary.updated == summary.skipped == summary.removed == 0
    assert summary.chunks_created > 6
    prose, slides = blank_repository.list_documents()
    assert (prose.title, prose.page_count) == ("Database Systems", 3)
    assert (slides.title, slides.page_count, slides.chunk_count) == ("slides", 6, 6)


def test_embedding_model_is_recorded(docs: Path, blank_repository: Repository) -> None:
    write_pdf(docs / "prose.pdf", prose_pages(1))

    run(docs, blank_repository)

    info = blank_repository.get_embedding_info()
    assert info is not None
    assert (info.model, info.dimension) == (FAKE_MODEL, FAKE_DIMENSION)


def test_ingesting_a_single_file(docs: Path, blank_repository: Repository) -> None:
    path = write_pdf(docs / "prose.pdf", prose_pages(1))
    write_pdf(docs / "other.pdf", prose_pages(1))

    summary = run(path, blank_repository)

    assert summary.added == 1
    assert [d.file_name for d in blank_repository.list_documents()] == ["prose.pdf"]


def test_unchanged_files_are_skipped_without_embedding(
    docs: Path, blank_repository: Repository
) -> None:
    write_pdf(docs / "prose.pdf", prose_pages(2))
    run(docs, blank_repository)
    before = blank_repository.list_documents()
    embedder = FakeEmbedder()

    summary = run(docs, blank_repository, embedder)

    assert summary.skipped == 1
    assert summary.added == summary.updated == summary.chunks_created == 0
    assert embedder.passage_count == 0
    assert blank_repository.list_documents() == before


def test_changed_files_are_reindexed(docs: Path, blank_repository: Repository) -> None:
    path = write_pdf(docs / "doc.pdf", [[["Original wording about tables"]]])
    run(docs, blank_repository)

    write_pdf(path, [[["Revised wording about indexes"]]])
    summary = run(docs, blank_repository)

    assert summary.updated == 1
    assert summary.added == 0
    assert len(blank_repository.list_documents()) == 1
    assert blank_repository.search_keyword('"Original"', 5) == []
    assert len(blank_repository.search_keyword('"Revised"', 5)) == 1


def test_prune_removes_documents_whose_files_are_gone(
    docs: Path, blank_repository: Repository
) -> None:
    keep = write_pdf(docs / "keep.pdf", prose_pages(1))
    gone = write_pdf(docs / "gone.pdf", prose_pages(1))
    run(docs, blank_repository)

    gone.unlink()
    summary = run(docs, blank_repository, prune=True)

    assert summary.removed == 1
    assert [d.path for d in blank_repository.list_documents()] == [str(keep)]


def test_without_prune_missing_files_stay_indexed(docs: Path, blank_repository: Repository) -> None:
    write_pdf(docs / "keep.pdf", prose_pages(1))
    gone = write_pdf(docs / "gone.pdf", prose_pages(1))
    run(docs, blank_repository)

    gone.unlink()
    summary = run(docs, blank_repository)

    assert summary.removed == 0
    assert len(blank_repository.list_documents()) == 2


def test_prune_only_touches_documents_under_the_ingested_path(
    tmp_path: Path, blank_repository: Repository
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    write_pdf(first / "keep.pdf", prose_pages(1))
    outside = write_pdf(first / "outside.pdf", prose_pages(1))
    write_pdf(second / "doc.pdf", prose_pages(1))
    run(first, blank_repository)
    run(second, blank_repository)

    outside.unlink()
    summary = run(second, blank_repository, prune=True)

    assert summary.removed == 0
    assert len(blank_repository.list_documents()) == 3


def test_missing_path_with_prune_is_an_error_and_removes_nothing(
    docs: Path, blank_repository: Repository
) -> None:
    write_pdf(docs / "doc.pdf", prose_pages(1))
    run(docs, blank_repository)

    with pytest.raises(IngestPathError):
        run(docs.parent / "unmounted", blank_repository, prune=True)

    assert len(blank_repository.list_documents()) == 1


def test_prune_refuses_when_the_directory_looks_unmounted(
    docs: Path, blank_repository: Repository
) -> None:
    path = write_pdf(docs / "doc.pdf", prose_pages(1))
    run(docs, blank_repository)

    path.unlink()
    messages: list[str] = []
    summary = ingest(docs, blank_repository, FakeEmbedder(), options(prune=True), messages.append)

    assert summary.removed == 0
    assert len(blank_repository.list_documents()) == 1
    assert any("nothing was pruned" in message for message in messages)


def test_scanned_documents_are_reported_and_not_parsed_again(
    docs: Path, blank_repository: Repository
) -> None:
    path = write_pdf(docs / "scan.pdf", [[], []])

    first = run(docs, blank_repository)
    second = run(docs, blank_repository)

    assert first.scanned == [str(path)]
    assert first.added == 1
    assert first.chunks_created == 0
    assert second.skipped == 1
    assert second.scanned == [str(path)]
    [document] = blank_repository.list_documents()
    assert (document.page_count, document.chunk_count) == (2, 0)


def test_pages_without_text_are_skipped_but_still_counted(
    docs: Path, blank_repository: Repository
) -> None:
    write_pdf(docs / "gap.pdf", [[["First page text"]], [], [["Third page text"]]])

    run(docs, blank_repository)

    [document] = blank_repository.list_documents()
    assert document.page_count == 3
    pages = [blank_repository.get_page(document.id, number) for number in (1, 2, 3)]
    assert [page.text if page else None for page in pages] == [
        "First page text",
        None,
        "Third page text",
    ]


def test_printed_page_numbers_are_stored_and_cited(
    docs: Path, blank_repository: Repository
) -> None:
    labels = [(0, "ROMAN_LOWER", 1), (1, "ARABIC", 1)]
    write_pdf(docs / "book.pdf", prose_pages(3), page_labels=labels)

    run(docs, blank_repository)

    [document] = blank_repository.list_documents()
    pages = [blank_repository.get_page(document.id, number) for number in (1, 2, 3)]
    assert [page.label for page in pages if page is not None] == ["i", "1", "2"]
    results = blank_repository.search_keyword('"Section"', 10)
    assert {(r.chunk.page_number, r.chunk.page_label) for r in results} == {
        (1, "i"),
        (2, "1"),
        (3, "2"),
    }


def test_unreadable_file_is_reported_and_others_continue(
    docs: Path, blank_repository: Repository
) -> None:
    bad = docs / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    write_pdf(docs / "good.pdf", prose_pages(1))

    summary = run(docs, blank_repository)

    assert summary.added == 1
    [failure] = summary.failed
    assert failure.path == str(bad)
    assert "bad.pdf" in failure.reason


def test_file_that_turns_corrupt_keeps_its_previous_version(
    docs: Path, blank_repository: Repository
) -> None:
    path = write_pdf(docs / "doc.pdf", [[["Stable searchable wording"]]])
    run(docs, blank_repository)

    path.write_bytes(b"truncated")
    summary = run(docs, blank_repository)

    assert len(summary.failed) == 1
    assert summary.updated == 0
    assert len(blank_repository.search_keyword('"searchable"', 5)) == 1


def test_new_version_without_text_keeps_the_searchable_one(
    docs: Path, blank_repository: Repository
) -> None:
    path = write_pdf(docs / "doc.pdf", [[["Stable searchable wording"]]])
    run(docs, blank_repository)

    write_pdf(path, [[]])
    summary = run(docs, blank_repository)

    assert summary.updated == 0
    assert "previous one was kept" in summary.failed[0].reason
    assert len(blank_repository.search_keyword('"searchable"', 5)) == 1


def test_embedder_failure_stops_the_run_and_keeps_the_previous_version(
    docs: Path, blank_repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_pdf(docs / "doc.pdf", [[["Stable searchable wording"]]])
    run(docs, blank_repository)
    write_pdf(path, [[["Replacement wording"]]])
    embedder = FakeEmbedder()

    def fail(_texts: object) -> list[list[float]]:
        raise ModelUnavailableError("model is gone")

    monkeypatch.setattr(embedder, "embed_passages", fail)

    with pytest.raises(ModelUnavailableError):
        run(docs, blank_repository, embedder)

    assert len(blank_repository.search_keyword('"searchable"', 5)) == 1
    assert blank_repository.search_keyword('"Replacement"', 5) == []


def test_moved_file_is_added_and_its_old_path_pruned(
    docs: Path, blank_repository: Repository
) -> None:
    old = write_pdf(docs / "old.pdf", prose_pages(1))
    run(docs, blank_repository)

    new = old.rename(docs / "new.pdf")
    summary = run(docs, blank_repository, prune=True)

    assert (summary.added, summary.removed) == (1, 1)
    assert [d.path for d in blank_repository.list_documents()] == [str(new)]


def test_prune_keeps_documents_it_cannot_check(
    docs: Path, blank_repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pdf(docs / "keep.pdf", prose_pages(1))
    uncertain = write_pdf(docs / "uncertain.pdf", prose_pages(1))
    run(docs, blank_repository)
    real_stat = Path.stat

    def stat(path: Path, **kwargs: bool) -> object:
        if path == uncertain:
            raise PermissionError("denied")
        return real_stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    messages: list[str] = []
    summary = ingest(
        docs.parent / docs.name,
        blank_repository,
        FakeEmbedder(),
        options(prune=True),
        messages.append,
    )

    assert summary.removed == 0
    assert len(blank_repository.list_documents()) == 2
    assert any("could not be checked" in message for message in messages)


def test_different_model_is_refused_before_anything_changes(
    docs: Path, blank_repository: Repository
) -> None:
    write_pdf(docs / "doc.pdf", prose_pages(1))
    run(docs, blank_repository)
    write_pdf(docs / "new.pdf", prose_pages(1))

    with pytest.raises(ModelMismatchError, match="--rebuild"):
        run(docs, blank_repository, FakeEmbedder(model_name="other/model"))

    assert len(blank_repository.list_documents()) == 1


def test_different_chunk_settings_are_refused_before_anything_changes(
    docs: Path, blank_repository: Repository
) -> None:
    write_pdf(docs / "doc.pdf", prose_pages(1))
    run(docs, blank_repository)
    write_pdf(docs / "new.pdf", prose_pages(1))
    changed = IngestOptions(chunk_size=500, chunk_overlap=30)

    with pytest.raises(ChunkSettingsMismatchError, match="--rebuild"):
        ingest(docs, blank_repository, FakeEmbedder(), changed)

    assert len(blank_repository.list_documents()) == 1


def test_progress_is_reported_per_file(docs: Path, blank_repository: Repository) -> None:
    write_pdf(docs / "doc.pdf", prose_pages(1))
    messages: list[str] = []

    ingest(docs, blank_repository, FakeEmbedder(), options(), messages.append)

    assert len(messages) == 1
    assert messages[0].startswith("[1/1] doc.pdf: added")
