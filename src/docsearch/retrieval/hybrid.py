"""Hybrid search: reciprocal rank fusion of keyword and vector results."""

from collections.abc import Sequence

from docsearch.retrieval.base import MAX_SEARCH_K, Retriever, SearchResult, validate_k
from docsearch.store.models import ChunkRecord

RRF_CONSTANT = 60
_CANDIDATES_PER_RESULT = 4


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[SearchResult]], k: int, constant: int = RRF_CONSTANT
) -> list[SearchResult]:
    """Merge ranked lists by summing 1 / (constant + rank) for each chunk.

    Only ranks are used because BM25 scores and cosine similarities are not comparable.
    The chunk id breaks ties so that results are deterministic.
    """
    scores: dict[int, float] = {}
    chunks: dict[int, ChunkRecord] = {}
    for results in ranked_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result.chunk.id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (constant + rank)
            chunks[chunk_id] = result.chunk
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [SearchResult(chunk=chunks[id_], score=scores[id_]) for id_ in ordered[:k]]


class HybridRetriever:
    """Combines other retrievers, so that each one covers what the others miss."""

    def __init__(self, retrievers: Sequence[Retriever]) -> None:
        self._retrievers = retrievers

    def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
        """Return up to k results, best first, optionally limited to matching documents."""
        validate_k(k)
        candidates = min(k * _CANDIDATES_PER_RESULT, MAX_SEARCH_K)
        ranked_lists = [
            retriever.search(query, candidates, document) for retriever in self._retrievers
        ]
        return reciprocal_rank_fusion(ranked_lists, k)
