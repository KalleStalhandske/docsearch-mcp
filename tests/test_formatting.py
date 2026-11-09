from datetime import UTC, datetime, timedelta, timezone

from docsearch.formatting import (
    format_citation,
    format_count,
    format_documents,
    format_nothing_searchable,
    format_page,
    format_results,
    format_stats,
)
from docsearch.retrieval.base import SearchResult
from docsearch.store.models import (
    ChunkRecord,
    ChunkSettings,
    DocumentRecord,
    EmbeddingInfo,
    IndexStats,
    PageRecord,
)


def result(file_name: str, page: int, text: str, label: str | None = None) -> SearchResult:
    return SearchResult(
        chunk=ChunkRecord(
            id=page,
            document_id=1,
            file_path=f"/docs/{file_name}",
            file_name=file_name,
            title="Title",
            page_number=page,
            page_label=label,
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
        "--- Result 1: a.pdf, p. 3 ---\nFirst text.\n\n--- Result 2: b.pdf, p. 7 ---\nSecond text."
    )


def test_results_with_a_printed_page_number_give_both_numbers() -> None:
    text = format_results("query", [result("book.pdf", 344, "Text.", label="321")])

    assert text.startswith("--- Result 1: book.pdf, p. 321, PDF p. 344 ---\n")


def test_citation_names_the_pdf_page_once_when_the_printed_number_agrees() -> None:
    assert format_citation("a.pdf", 5, "5") == "a.pdf, p. 5"
    assert format_citation("a.pdf", 5, None) == "a.pdf, p. 5"
    assert format_citation("a.pdf", 12, "xii") == "a.pdf, p. xii, PDF p. 12"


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
    page = PageRecord(page_number=2, label=None, text="Body")

    assert format_page(document(), page) == "databases.pdf, p. 2 of 12\n\nBody"


def test_page_with_a_printed_number_is_labeled_with_both_numbers() -> None:
    page = PageRecord(page_number=4, label="2", text="Body")

    assert format_page(document(), page) == "databases.pdf, p. 2, PDF p. 4 of 12\n\nBody"


def test_stats_include_totals_and_model() -> None:
    stats = IndexStats(
        document_count=2,
        page_count=30,
        chunk_count=90,
        embedding=EmbeddingInfo(model="some/model", dimension=768),
        chunk_settings=ChunkSettings(size=1000, overlap=150),
    )

    assert format_stats(stats) == (
        "Documents: 2\nPages: 30\nChunks: 90\nEmbedding model: some/model (768 dimensions)\n"
        "Chunk settings: 1000 characters, 150 overlap"
    )


def test_stats_of_an_empty_index_have_no_model() -> None:
    stats = IndexStats(
        document_count=0, page_count=0, chunk_count=0, embedding=None, chunk_settings=None
    )

    assert "Embedding model: none" in format_stats(stats)
    assert "Chunk settings: none" in format_stats(stats)


def test_counts_use_the_singular_only_for_one() -> None:
    assert [format_count(n, "page") for n in (0, 1, 2)] == ["0 pages", "1 page", "2 pages"]


def test_nothing_searchable_points_to_ocr_and_the_document_list() -> None:
    text = format_nothing_searchable()

    assert "OCR" in text
    assert "list_documents" in text
