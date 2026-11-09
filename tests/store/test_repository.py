import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from docsearch.errors import (
    AmbiguousDocumentError,
    ChunkSettingsMismatchError,
    DocumentNotFoundError,
    ModelMismatchError,
)
from docsearch.store.database import open_existing, open_for_writing
from docsearch.store.models import (
    ChunkSettings,
    EmbeddingInfo,
    NewChunk,
    NewDocument,
    NewPage,
    PageRecord,
)
from docsearch.store.repository import Repository

INGESTED_AT = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)


def make_document(
    path: str = "/docs/databases.pdf",
    title: str = "Databases",
    texts: tuple[str, ...] = ("Boyce-Codd normal form", "Query optimization"),
    embedding: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0),
    content_hash: str = "hash",
    *,
    labels: tuple[str | None, ...] = (),
) -> NewDocument:
    page_labels = labels or (None,) * len(texts)
    return NewDocument(
        path=path,
        file_name=path.rsplit("/", maxsplit=1)[-1],
        title=title,
        content_hash=content_hash,
        page_count=len(texts),
        ingested_at=INGESTED_AT,
        pages=[
            NewPage(page_number=i, text=text, label=label)
            for i, (text, label) in enumerate(zip(texts, page_labels, strict=True), start=1)
        ],
        chunks=[
            NewChunk(page_number=i, chunk_index=i - 1, text=text, embedding=list(embedding))
            for i, text in enumerate(texts, start=1)
        ],
    )


def test_embedding_info_round_trip(repository: Repository) -> None:
    assert repository.get_embedding_info() == EmbeddingInfo(model="fake/model", dimension=4)


@pytest.mark.parametrize(
    "info",
    [
        EmbeddingInfo(model="other/model", dimension=4),
        EmbeddingInfo(model="other/model", dimension=8),
    ],
)
def test_recording_a_different_model_is_refused(
    repository: Repository, info: EmbeddingInfo
) -> None:
    with pytest.raises(ModelMismatchError, match="--rebuild"):
        repository.set_embedding_info(info)

    assert repository.get_embedding_info() == EmbeddingInfo(model="fake/model", dimension=4)


@pytest.mark.parametrize("model", ["fake/model", "FAKE/Model"])
def test_recording_the_same_model_again_is_allowed(repository: Repository, model: str) -> None:
    repository.set_embedding_info(EmbeddingInfo(model=model, dimension=4))


def test_saved_document_is_listed_with_chunk_count(repository: Repository) -> None:
    repository.save_document(make_document())

    [document] = repository.list_documents()

    assert document.file_name == "databases.pdf"
    assert document.title == "Databases"
    assert document.page_count == 2
    assert document.chunk_count == 2
    assert document.ingested_at == INGESTED_AT


def test_get_document_by_path(repository: Repository) -> None:
    repository.save_document(make_document())

    found = repository.get_document_by_path("/docs/databases.pdf")

    assert found is not None
    assert found.content_hash == "hash"
    assert repository.get_document_by_path("/docs/other.pdf") is None


def test_saving_same_path_replaces_all_content(repository: Repository) -> None:
    repository.save_document(make_document(texts=("old text", "more old text")))
    repository.save_document(make_document(texts=("new text",), content_hash="changed"))

    [document] = repository.list_documents()

    assert document.content_hash == "changed"
    assert document.chunk_count == 1
    assert repository.search_keyword('"old"', 5) == []
    assert len(repository.search_keyword('"new"', 5)) == 1
    assert len(repository.search_vector([1.0, 0.0, 0.0, 0.0], 5)) == 1


def test_delete_document_removes_everything(repository: Repository, db_path: Path) -> None:
    repository.save_document(make_document())
    document_id = repository.list_documents()[0].id

    repository.delete_document("/docs/databases.pdf")

    assert repository.list_documents() == []
    assert repository.get_page(document_id, 1) is None
    assert repository.search_keyword('"normal"', 5) == []
    assert repository.search_vector([1.0, 0.0, 0.0, 0.0], 5) == []
    # search_vector joins chunks, which would hide orphaned rows in the vector table.
    connection = open_existing(db_path)
    assert connection.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 0
    connection.close()


def test_document_ids_are_not_reused_after_deletion(repository: Repository) -> None:
    first_id = repository.save_document(make_document())
    repository.delete_document("/docs/databases.pdf")

    assert repository.save_document(make_document()) != first_id


def test_get_page(repository: Repository) -> None:
    document_id = repository.save_document(make_document(labels=("v", "vi")))

    assert repository.get_page(document_id, 2) == PageRecord(
        page_number=2, label="vi", text="Query optimization"
    )
    assert repository.get_page(document_id, 3) is None


def test_searches_return_the_printed_page_number(repository: Repository) -> None:
    repository.save_document(make_document(labels=("17", None)))

    [keyword] = repository.search_keyword('"normal"', 5)
    vector = repository.search_vector([1.0, 0.0, 0.0, 0.0], 5)

    assert keyword.chunk.page_label == "17"
    assert {(r.chunk.page_number, r.chunk.page_label) for r in vector} == {(1, "17"), (2, None)}


def test_keyword_search_returns_citation_fields(repository: Repository) -> None:
    repository.save_document(make_document())

    [result] = repository.search_keyword('"optimization"', 5)

    assert result.chunk.file_path == "/docs/databases.pdf"
    assert result.chunk.file_name == "databases.pdf"
    assert result.chunk.title == "Databases"
    assert result.chunk.page_number == 2
    assert result.chunk.chunk_index == 1
    assert result.score > 0


def test_keyword_search_ranks_better_matches_first(repository: Repository) -> None:
    repository.save_document(
        make_document(texts=("index once among many other words here", "index index index"))
    )

    results = repository.search_keyword('"index"', 5)

    assert [r.chunk.page_number for r in results] == [2, 1]
    assert results[0].score > results[1].score


def test_keyword_search_keeps_swedish_words_with_diacritics_distinct(
    repository: Repository,
) -> None:
    repository.save_document(make_document(texts=("studenten får betyg", "min far undervisar")))

    assert [r.chunk.page_number for r in repository.search_keyword('"får"', 5)] == [1]
    assert [r.chunk.page_number for r in repository.search_keyword('"far"', 5)] == [2]


def test_vector_search_orders_by_similarity(repository: Repository) -> None:
    repository.save_document(make_document(path="/d/a.pdf", texts=("a",), embedding=(1, 0, 0, 0)))
    repository.save_document(make_document(path="/d/b.pdf", texts=("b",), embedding=(0, 1, 0, 0)))

    results = repository.search_vector([0.1, 1.0, 0.0, 0.0], 2)

    assert [r.chunk.file_name for r in results] == ["b.pdf", "a.pdf"]
    assert results[0].score > results[1].score


def test_filters_apply_during_search_and_still_return_k_results(repository: Repository) -> None:
    repository.save_document(
        make_document(path="/d/near.pdf", texts=("term one", "term two"), embedding=(1, 0, 0, 0))
    )
    far_id = repository.save_document(
        make_document(path="/d/far.pdf", texts=("term three", "term four"), embedding=(0, 1, 0, 0))
    )

    vector_results = repository.search_vector([1.0, 0.0, 0.0, 0.0], 2, document_ids=[far_id])
    keyword_results = repository.search_keyword('"term"', 2, document_ids=[far_id])

    assert [r.chunk.file_name for r in vector_results] == ["far.pdf", "far.pdf"]
    assert [r.chunk.file_name for r in keyword_results] == ["far.pdf", "far.pdf"]


def test_filter_on_several_documents_keeps_k_and_global_order(repository: Repository) -> None:
    first = repository.save_document(
        make_document(path="/d/a.pdf", texts=("term a", "term b"), embedding=(1, 0, 0, 0))
    )
    second = repository.save_document(
        make_document(path="/d/b.pdf", texts=("term c", "term d"), embedding=(0, 1, 0, 0))
    )
    repository.save_document(
        make_document(path="/d/c.pdf", texts=("term e",), embedding=(1, 0, 0, 0))
    )

    results = repository.search_vector([0.0, 1.0, 0.0, 0.0], 3, document_ids=[first, second])

    assert len(results) == 3
    assert [r.chunk.file_name for r in results] == ["b.pdf", "b.pdf", "a.pdf"]
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_empty_document_filter_returns_nothing(repository: Repository) -> None:
    repository.save_document(make_document())

    assert repository.search_keyword('"normal"', 5, document_ids=[]) == []
    assert repository.search_vector([1.0, 0.0, 0.0, 0.0], 5, document_ids=[]) == []


def test_find_documents_ignores_case_including_swedish_letters(repository: Repository) -> None:
    repository.save_document(make_document(path="/d/ÅRSBOK.pdf", title="Annual"))
    repository.save_document(make_document(path="/d/other.pdf", title="Övningar i SQL"))

    assert [d.file_name for d in repository.find_documents("årsbok")] == ["ÅRSBOK.pdf"]
    assert [d.file_name for d in repository.find_documents("övningar")] == ["other.pdf"]
    assert repository.find_documents("missing") == []


def test_find_documents_prefers_an_exact_id_over_a_name_containing_it(
    repository: Repository,
) -> None:
    wanted = repository.save_document(make_document(path="/d/first.pdf", title="First"))
    repository.save_document(make_document(path=f"/d/report_{wanted}.pdf", title="Report"))

    assert [d.file_name for d in repository.find_documents(str(wanted))] == ["first.pdf"]
    assert [d.file_name for d in repository.find_documents(f" {wanted} ")] == ["first.pdf"]


def test_find_documents_ignores_surrounding_whitespace(repository: Repository) -> None:
    repository.save_document(make_document(path="/d/databases.pdf"))

    assert len(repository.find_documents("  datab ")) == 1


def test_resolve_document_accepts_id_name_and_partial_name(repository: Repository) -> None:
    document_id = repository.save_document(make_document(path="/d/databases.pdf"))

    assert repository.resolve_document(str(document_id)).id == document_id
    assert repository.resolve_document("databases.pdf").id == document_id
    assert repository.resolve_document("/d/databases.pdf").id == document_id
    assert repository.resolve_document("datab").id == document_id


def test_resolve_document_prefers_exact_match_over_partial(repository: Repository) -> None:
    repository.save_document(make_document(path="/d/sql.pdf", title="SQL"))
    repository.save_document(make_document(path="/d/sql-advanced.pdf", title="Advanced"))

    assert repository.resolve_document("sql.pdf").file_name == "sql.pdf"


def test_resolve_document_reports_unknown_reference(repository: Repository) -> None:
    with pytest.raises(DocumentNotFoundError, match="list_documents"):
        repository.resolve_document("missing")


@pytest.mark.parametrize("reference", ["", "   "])
def test_blank_reference_matches_nothing(repository: Repository, reference: str) -> None:
    repository.save_document(make_document())

    assert repository.find_documents(reference) == []
    with pytest.raises(DocumentNotFoundError):
        repository.resolve_document(reference)


def test_resolve_document_lists_candidates_when_ambiguous(repository: Repository) -> None:
    repository.save_document(make_document(path="/a/notes.pdf"))
    repository.save_document(make_document(path="/b/notes.pdf"))

    with pytest.raises(AmbiguousDocumentError) as excinfo:
        repository.resolve_document("notes.pdf")

    assert "/a/notes.pdf" in str(excinfo.value)
    assert "/b/notes.pdf" in str(excinfo.value)


def test_failed_save_keeps_previous_version(repository: Repository) -> None:
    repository.save_document(make_document(texts=("original text",)))
    broken = make_document(embedding=(1.0, 0.0))

    with pytest.raises(sqlite3.OperationalError, match=r"(?i)dimension"):
        repository.save_document(broken)

    [document] = repository.list_documents()
    assert document.chunk_count == 1
    assert len(repository.search_keyword('"original"', 5)) == 1


def test_stats_totals(repository: Repository) -> None:
    repository.save_document(make_document(path="/d/a.pdf"))
    repository.save_document(make_document(path="/d/b.pdf", texts=("only page",)))

    stats = repository.get_stats()

    assert (stats.document_count, stats.page_count, stats.chunk_count) == (2, 3, 3)
    assert stats.embedding == EmbeddingInfo(model="fake/model", dimension=4)


def test_vector_search_without_vector_table_is_empty(db_path: Path) -> None:
    connection = open_for_writing(db_path)
    repository = Repository(connection)

    assert repository.get_embedding_info() is None
    assert repository.search_vector([1.0], 1) == []
    connection.close()


def test_chunk_settings_are_recorded_when_none_are_stored(repository: Repository) -> None:
    assert repository.get_chunk_settings() is None

    repository.set_chunk_settings(ChunkSettings(size=1000, overlap=150))

    assert repository.get_chunk_settings() == ChunkSettings(size=1000, overlap=150)
    assert repository.get_stats().chunk_settings == ChunkSettings(size=1000, overlap=150)


def test_same_chunk_settings_are_accepted_again(repository: Repository) -> None:
    repository.set_chunk_settings(ChunkSettings(size=1000, overlap=150))

    repository.set_chunk_settings(ChunkSettings(size=1000, overlap=150))

    assert repository.get_chunk_settings() == ChunkSettings(size=1000, overlap=150)


def test_different_chunk_settings_are_refused(repository: Repository) -> None:
    repository.set_chunk_settings(ChunkSettings(size=1000, overlap=150))

    with pytest.raises(ChunkSettingsMismatchError, match="--rebuild"):
        repository.set_chunk_settings(ChunkSettings(size=1000, overlap=100))
    assert repository.get_chunk_settings() == ChunkSettings(size=1000, overlap=150)
