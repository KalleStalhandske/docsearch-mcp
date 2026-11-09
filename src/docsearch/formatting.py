"""Turns results into citation-friendly text for the model and the command line."""

from collections.abc import Sequence
from datetime import UTC

from docsearch.retrieval.base import SearchResult
from docsearch.store.models import DocumentRecord, IndexStats, PageRecord


def format_results(query: str, results: Sequence[SearchResult]) -> str:
    """Format results as a numbered list, labeled with the file name and page to cite."""
    if not results:
        return (
            f"No results for '{query}'. Try rephrasing the query or translating it "
            "to the language of the documents."
        )
    # Labels look unlike anything in a document. A reference list contains lines such as
    # "[2] Smith, ...", and those must not be mistaken for another result to cite.
    return "\n\n".join(
        f"--- Result {number}: {_cite_chunk(result)} ---\n{result.chunk.text}"
        for number, result in enumerate(results, start=1)
    )


def format_nothing_searchable() -> str:
    """Explain an empty result that rephrasing the query could never improve."""
    return (
        "None of the documents searched have any text to search. Either nothing is indexed "
        "yet, or they are scanned PDFs, which would need OCR. Use list_documents to check."
    )


def format_documents(documents: Sequence[DocumentRecord]) -> str:
    """List indexed documents with their size and when they were ingested."""
    if not documents:
        return "No documents are indexed yet. Run `docsearch ingest <path>` to add some."
    return "\n".join(_format_document(document) for document in documents)


def format_page(document: DocumentRecord, page: PageRecord) -> str:
    """Label the text of one page with the file name and page to cite."""
    citation = format_citation(document.file_name, page.page_number, page.label)
    return f"{citation} of {document.page_count}\n\n{page.text}"


def format_citation(file_name: str, page_number: int, label: str | None) -> str:
    """Name a page by its printed number, followed by its PDF page number if they differ.

    Readers of a printed book look up the printed number, while a PDF viewer and get_page
    need the position in the file, so both are given whenever they disagree.
    """
    if label is None or label == str(page_number):
        return f"{file_name}, p. {page_number}"
    return f"{file_name}, p. {label}, PDF p. {page_number}"


def format_stats(stats: IndexStats) -> str:
    """Summarize the contents of an index."""
    model = (
        f"{stats.embedding.model} ({stats.embedding.dimension} dimensions)"
        if stats.embedding
        else "none"
    )
    chunking = (
        f"{stats.chunk_settings.size} characters, {stats.chunk_settings.overlap} overlap"
        if stats.chunk_settings
        else "none"
    )
    return (
        f"Documents: {stats.document_count}\n"
        f"Pages: {stats.page_count}\n"
        f"Chunks: {stats.chunk_count}\n"
        f"Embedding model: {model}\n"
        f"Chunk settings: {chunking}"
    )


def _cite_chunk(result: SearchResult) -> str:
    chunk = result.chunk
    return format_citation(chunk.file_name, chunk.page_number, chunk.page_label)


def _format_document(document: DocumentRecord) -> str:
    ingested = document.ingested_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    pages = format_count(document.page_count, "page")
    chunks = format_count(document.chunk_count, "chunk")
    note = ", no extractable text (scanned?)" if document.chunk_count == 0 else ""
    return (
        f"{document.id}: {document.file_name} - {document.title} ({pages}, {chunks}{note}), "
        f"ingested {ingested}"
    )


def format_count(number: int, noun: str) -> str:
    """Format a count with its noun, in the singular for exactly one."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"
