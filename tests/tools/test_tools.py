import importlib
import pkgutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import docsearch.tools
from docsearch.errors import (
    AmbiguousDocumentError,
    DocumentNotFoundError,
    InvalidToolInputError,
    ModelMismatchError,
    PageNotFoundError,
)
from docsearch.ingest.pipeline import IngestOptions, ingest
from docsearch.store.models import NewDocument
from docsearch.store.repository import Repository
from docsearch.tools import TOOLS, get_page, list_documents, search_documents
from docsearch.tools.base import Tool, ToolContext
from tests.fakes import FakeEmbedder
from tests.pdf_factory import prose_pages, write_pdf

SEARCH = search_documents.TOOL
LIST = list_documents.TOOL
PAGE = get_page.TOOL


def test_every_tool_is_registered_once_with_a_usable_shape() -> None:
    assert [tool.name for tool in TOOLS] == ["search_documents", "list_documents", "get_page"]
    for tool in TOOLS:
        assert isinstance(tool, Tool)
        assert tool.description
        assert tool.input_schema["type"] == "object"


def test_every_tool_module_is_registered() -> None:
    names = {
        module.name
        for module in pkgutil.iter_modules(docsearch.tools.__path__)
        if module.name != "base"
    }

    for name in names:
        module = importlib.import_module(f"docsearch.tools.{name}")
        assert module.TOOL in TOOLS, f"{name} is not registered in TOOLS"


def test_search_schema_advertises_defaults_and_limits() -> None:
    schema = SEARCH.input_schema

    assert schema["required"] == ["query"]
    assert schema["properties"]["k"]["default"] == 6
    assert schema["properties"]["k"]["maximum"] == 20
    assert schema["properties"]["strategy"]["default"] == "hybrid"
    assert schema["$defs"]["Strategy"]["enum"] == ["keyword", "vector", "hybrid"]


def test_search_description_tells_the_model_to_cite() -> None:
    assert "Cite the file name and page" in SEARCH.description


@pytest.mark.parametrize("strategy", ["keyword", "vector", "hybrid"])
def test_search_returns_labeled_results_with_every_strategy(
    context: ToolContext, strategy: str
) -> None:
    output = SEARCH.run(context, {"query": "transactions", "strategy": strategy, "k": 2})

    assert output.startswith("--- Result 1: ")
    assert ", p. " in output
    assert output.count("--- Result") == 2


def test_search_defaults_to_six_results(context: ToolContext) -> None:
    assert SEARCH.run(context, {"query": "databases"}).count("--- Result") == 6


def test_search_can_be_limited_to_a_document(context: ToolContext) -> None:
    output = SEARCH.run(context, {"query": "text", "document": "gaps"})

    assert "gaps.pdf" in output
    assert "databases.pdf" not in output


def test_search_can_be_limited_to_a_document_id(context: ToolContext) -> None:
    document_id = next(
        document.id
        for document in context.repository.list_documents()
        if document.file_name == "gaps.pdf"
    )

    output = SEARCH.run(context, {"query": "text", "document": str(document_id)})

    assert "gaps.pdf" in output
    assert "databases.pdf" not in output


def test_search_with_an_unknown_document_is_an_error(context: ToolContext) -> None:
    with pytest.raises(DocumentNotFoundError):
        SEARCH.run(context, {"query": "text", "document": "missing"})


def test_keyword_search_without_matches_explains_itself(context: ToolContext) -> None:
    output = SEARCH.run(context, {"query": "xylophone", "strategy": "keyword"})

    assert "No results" in output


def add_scanned_document(context: ToolContext) -> None:
    context.repository.save_document(
        NewDocument(
            path="/docs/scan.pdf",
            file_name="scan.pdf",
            title="Scan",
            content_hash="scan",
            page_count=2,
            ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
            pages=[],
            chunks=[],
        )
    )


def test_searching_only_scanned_documents_does_not_suggest_rephrasing(
    context: ToolContext,
) -> None:
    add_scanned_document(context)

    output = SEARCH.run(context, {"query": "text", "document": "scan"})

    assert "OCR" in output
    assert "rephras" not in output


def test_searching_an_empty_index_does_not_suggest_rephrasing(
    blank_repository: Repository,
) -> None:
    empty = ToolContext(blank_repository, FakeEmbedder())

    output = SEARCH.run(empty, {"query": "text"})

    assert "nothing is indexed" in output


def test_keyword_search_does_not_use_the_embedder(context: ToolContext) -> None:
    embedder = context.embedder
    assert isinstance(embedder, FakeEmbedder)

    SEARCH.run(context, {"query": "transactions", "strategy": "keyword"})

    assert embedder.query_count == 0


def test_search_refuses_an_index_from_another_model(context: ToolContext) -> None:
    other = ToolContext(context.repository, FakeEmbedder(model_name="other/model"))

    with pytest.raises(ModelMismatchError, match="--rebuild"):
        SEARCH.run(other, {"query": "transactions"})


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": 5},
        {"query": "q", "k": 0},
        {"query": "q", "k": 21},
        {"query": "q", "k": "many"},
        {"query": "q", "strategy": "magic"},
        {"query": "q", "unknown": True},
        {"query": "q", "document": ""},
        {"query": "q", "document": "   "},
    ],
)
def test_search_rejects_invalid_input(context: ToolContext, arguments: dict[str, Any]) -> None:
    with pytest.raises(InvalidToolInputError, match="search_documents"):
        SEARCH.run(context, arguments)


def test_validation_errors_name_the_field_and_the_limit(context: ToolContext) -> None:
    with pytest.raises(InvalidToolInputError, match=r"k: .*20"):
        SEARCH.run(context, {"query": "q", "k": 21})


def test_list_shows_every_document(context: ToolContext) -> None:
    output = LIST.run(context, {})

    assert "databases.pdf - Database Systems (3 pages" in output
    assert "gaps.pdf - gaps (3 pages" in output


def test_list_rejects_arguments(context: ToolContext) -> None:
    with pytest.raises(InvalidToolInputError):
        LIST.run(context, {"unexpected": 1})


def test_get_page_returns_the_page_with_a_citation_label(context: ToolContext) -> None:
    output = PAGE.run(context, {"document": "databases.pdf", "page": 2})

    assert output.startswith("databases.pdf, p. 2 of 3\n\n")
    assert "Section 6 opens" in output
    assert "Section 3 opens" not in output


def test_tools_cite_printed_and_pdf_pages(tmp_path: Path, blank_repository: Repository) -> None:
    labels = [(0, "ROMAN_LOWER", 1), (1, "ARABIC", 1)]
    write_pdf(tmp_path / "book.pdf", prose_pages(2), page_labels=labels)
    embedder = FakeEmbedder()
    ingest(tmp_path, blank_repository, embedder, IngestOptions(chunk_size=300, chunk_overlap=30))
    context = ToolContext(repository=blank_repository, embedder=embedder)

    search = SEARCH.run(context, {"query": "Section 6 opens", "k": 20})
    page = PAGE.run(context, {"document": "book.pdf", "page": 2})

    assert "book.pdf, p. 1, PDF p. 2 ---" in search
    assert "book.pdf, p. i, PDF p. 1 ---" in search
    assert page.startswith("book.pdf, p. 1, PDF p. 2 of 2\n\n")


def test_get_page_accepts_a_document_id(context: ToolContext) -> None:
    document_id = context.repository.list_documents()[0].id

    output = PAGE.run(context, {"document": str(document_id), "page": 1})

    assert output.startswith("databases.pdf, p. 1")


def test_get_page_beyond_the_end_says_how_many_pages_exist(context: ToolContext) -> None:
    with pytest.raises(PageNotFoundError, match="has 3 pages"):
        PAGE.run(context, {"document": "databases.pdf", "page": 4})


def test_get_page_beyond_the_end_of_a_one_page_document(context: ToolContext) -> None:
    context.repository.save_document(
        NewDocument(
            path="/docs/single.pdf",
            file_name="single.pdf",
            title="Single",
            content_hash="single",
            page_count=1,
            ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
            pages=[],
            chunks=[],
        )
    )

    with pytest.raises(PageNotFoundError, match="has 1 page,"):
        PAGE.run(context, {"document": "single.pdf", "page": 2})


def test_get_page_without_text_says_so(context: ToolContext) -> None:
    with pytest.raises(PageNotFoundError, match="no extractable text"):
        PAGE.run(context, {"document": "gaps.pdf", "page": 2})


def test_get_page_with_an_unknown_document_is_an_error(context: ToolContext) -> None:
    with pytest.raises(DocumentNotFoundError):
        PAGE.run(context, {"document": "missing.pdf", "page": 1})


def test_get_page_with_an_ambiguous_name_lists_candidates(context: ToolContext) -> None:
    existing = context.repository.list_documents()[0]
    context.repository.save_document(
        NewDocument(
            path="/other/databases.pdf",
            file_name=existing.file_name,
            title="Copy",
            content_hash="copy",
            page_count=1,
            ingested_at=existing.ingested_at,
            pages=[],
            chunks=[],
        )
    )

    with pytest.raises(AmbiguousDocumentError, match=r"/other/databases\.pdf"):
        PAGE.run(context, {"document": "databases.pdf", "page": 1})


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"document": "a.pdf"},
        {"page": 1},
        {"document": "", "page": 1},
        {"document": "a.pdf", "page": 0},
        {"document": "a.pdf", "page": "first"},
    ],
)
def test_get_page_rejects_invalid_input(context: ToolContext, arguments: dict[str, Any]) -> None:
    with pytest.raises(InvalidToolInputError, match="get_page"):
        PAGE.run(context, arguments)
