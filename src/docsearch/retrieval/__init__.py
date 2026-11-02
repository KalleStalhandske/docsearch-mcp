"""Retrieval strategies behind one interface."""

from docsearch.embedding.embedder import Embedder
from docsearch.retrieval.base import Retriever, Strategy
from docsearch.retrieval.hybrid import HybridRetriever
from docsearch.retrieval.keyword import KeywordRetriever
from docsearch.retrieval.vector import VectorRetriever
from docsearch.store.repository import Repository


def build_retriever(strategy: Strategy, repository: Repository, embedder: Embedder) -> Retriever:
    """Create the retriever for a strategy."""
    keyword = KeywordRetriever(repository)
    vector = VectorRetriever(repository, embedder)
    retrievers: dict[Strategy, Retriever] = {
        Strategy.KEYWORD: keyword,
        Strategy.VECTOR: vector,
        Strategy.HYBRID: HybridRetriever([keyword, vector]),
    }
    return retrievers[strategy]
