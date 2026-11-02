from datetime import UTC, datetime, timedelta, timezone

from docsearch.formatting import (
    format_count,
    format_documents,
    format_nothing_searchable,
    format_page,
    format_results,
    format_stats,
)
from docsearch.retrieval.base import SearchResult
from docsearch.store.models import ChunkRecord, DocumentRecord, EmbeddingInfo, IndexStats


def result(file_name: str, page: int, text: str) -> SearchResult:
    return SearchResult(
        chunk=ChunkRecord(
            id=page,
            document_id=1,
            file_path=f"/docs/{file_name}",
            file_name=file_name,
            title="Title",
            page_number=page,
            chunk_index=0,
            text=text,
        ),
        score=0.5,
    )


def document(
    chunk_count: int = 40,
    page_count: int = 12,
    ingested_at: datetime = datetime(2026, 3, 4, 5, 6, tzinfo=UTC),
) -> DocumentRecord:
    return DocumentRecord(
        id=3,
        path="/docs/databases.pdf",
        file_name="databases.pdf",
        title="Database Systems",
        content_hash="hash",
        page_count=page_count,
        chunk_count=chunk_count,
        ingested_at=ingested_at,
    )


def test_results_are_numbered_and_labeled_with_file_and_page() -> None:
    text = format_results(
        "query", [result("a.pdf", 3, "First text."), result("b.pdf", 7, "Second text.")]
    )

    assert text == (
        "--- Result 1: a.pdf, page 3 ---\nFirst text.\n\n"
        "--- Result 2: b.pdf, page 7 ---\nSecond text."
    )


def test_reference_lists_in_chunks_do_not_look_like_results() -> None:
    text = format_results("query", [result("a.pdf", 3, "[1] Codd, 1970.\n\n[2] Date, 2003.")])

    assert text.count("--- Result") == 1


def test_no_results_suggests_rephrasing_and_translating() -> None:
    text = format_results("okänt ord", [])

    assert "okänt ord" in text
    assert "rephrasing" in text
    assert "translating" in text


def test_documents_show_title_size_and_ingestion_time() -> None:
    assert format_documents([document()]) == (
        "3: databases.pdf - Database Systems (12 pages, 40 chunks), ingested 2026-03-04 05:06 UTC"
    )


def test_singular_counts_are_not_pluralized() -> None:
    assert "(1 page, 1 chunk)" in format_documents([document(chunk_count=1, page_count=1)])


def test_ingestion_time_is_always_shown_in_utc() -> None:
    plus_two = datetime(2026, 3, 4, 7, 6, tzinfo=timezone(timedelta(hours=2)))

    assert "2026-03-04 05:06 UTC" in format_documents([document(ingested_at=plus_two)])


def test_scanned_documents_are_marked() -> None:
    assert "no extractable text" in format_documents([document(chunk_count=0)])


def test_empty_document_list_points_to_ingest() -> None:
    assert "docsearch ingest" in format_documents([])


def test_page_is_labeled_for_citation() -> None:
    assert format_page(document(), 2, "Body") == "databases.pdf, page 2 of 12\n\nBody"


def test_stats_include_totals_and_model() -> None:
    stats = IndexStats(
        document_count=2,
        page_count=30,
        chunk_count=90,
        embedding=EmbeddingInfo(model="some/model", dimension=768),
    )

    assert format_stats(stats) == (
        "Documents: 2\nPages: 30\nChunks: 90\nEmbedding model: some/model (768 dimensions)"
    )


def test_stats_of_an_empty_index_have_no_model() -> None:
    stats = IndexStats(document_count=0, page_count=0, chunk_count=0, embedding=None)

    assert "Embedding model: none" in format_stats(stats)


def test_counts_use_the_singular_only_for_one() -> None:
    assert [format_count(n, "page") for n in (0, 1, 2)] == ["0 pages", "1 page", "2 pages"]


def test_nothing_searchable_points_to_ocr_and_the_document_list() -> None:
    text = format_nothing_searchable()

    assert "OCR" in text
    assert "list_documents" in text
