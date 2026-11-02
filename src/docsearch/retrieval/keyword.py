"""Keyword search with FTS5 and BM25 ranking."""

import re

from docsearch.retrieval.base import SearchResult, resolve_document_filter, validate_k
from docsearch.store.repository import Repository
from docsearch.text import normalize_unicode

_TERM = re.compile(r"\w+")


def build_match_expression(query: str) -> str | None:
    """Turn free text into a safe FTS5 expression, or None if it has no searchable terms.

    Only word characters are kept, which removes syntax such as ``*`` and ``:``, and
    quoting stops words such as ``NOT`` from being read as operators. The query is
    normalized like the indexed text, or decomposed letters would split words apart. Terms
    are joined with OR because FTS5's implicit AND would match almost nothing for a
    question in natural language, and BM25 ranks chunks with more of the terms higher anyway.
    """
    terms = _TERM.findall(normalize_unicode(query))
    return " OR ".join(f'"{term}"' for term in terms) or None


class KeywordRetriever:
    """Ranks chunks by BM25 relevance to the query terms."""

    def __init__(self, repository: Repository) -> None:
        self._repository = repository

    def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
        """Return up to k results, best first, optionally limited to matching documents."""
        validate_k(k)
        document_ids = resolve_document_filter(self._repository, document)
        expression = build_match_expression(query)
        if expression is None:
            return []
        return self._repository.search_keyword(expression, k, document_ids)
