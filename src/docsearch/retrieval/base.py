"""The Retriever protocol and result types shared by all strategies."""

from enum import StrEnum
from typing import Protocol

from docsearch.errors import DocumentNotFoundError
from docsearch.store.models import ScoredChunk
from docsearch.store.repository import Repository

SearchResult = ScoredChunk

# sqlite-vec refuses nearest-neighbour searches with a larger k.
MAX_SEARCH_K = 4096


class Strategy(StrEnum):
    """The available retrieval strategies."""

    KEYWORD = "keyword"
    VECTOR = "vector"
    HYBRID = "hybrid"


class Retriever(Protocol):
    """Finds the chunks most relevant to a query, without changing the store."""

    def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
        """Return up to k results, best first, optionally limited to matching documents."""
        ...


def validate_k(k: int) -> None:
    """Reject result counts that the search backends cannot serve."""
    if not 1 <= k <= MAX_SEARCH_K:
        raise ValueError(f"k must be between 1 and {MAX_SEARCH_K}, got {k}")


def resolve_document_filter(repository: Repository, document: str | None) -> list[int] | None:
    """Turn a document filter into ids; None means that all documents are searched."""
    if document is None:
        return None
    matches = repository.find_documents(document)
    if not matches:
        raise DocumentNotFoundError(
            f"No indexed document matches '{document}'. Use list_documents to see them."
        )
    return [match.id for match in matches]
