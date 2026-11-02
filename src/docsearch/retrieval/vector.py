"""Nearest-neighbour search over chunk embeddings."""

from docsearch.embedding.embedder import Embedder
from docsearch.errors import ModelMismatchError
from docsearch.retrieval.base import SearchResult, resolve_document_filter, validate_k
from docsearch.store.repository import Repository
from docsearch.text import normalize_unicode


class VectorRetriever:
    """Ranks chunks by cosine similarity between their embedding and the query's."""

    def __init__(self, repository: Repository, embedder: Embedder) -> None:
        self._repository = repository
        self._embedder = embedder

    def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
        """Return up to k results, best first, optionally limited to matching documents."""
        validate_k(k)
        document_ids = resolve_document_filter(self._repository, document)
        info = self._repository.get_embedding_info()
        if info is None:
            return []
        # Checked before embedding, since loading the model only to refuse would be slow.
        if info.model.casefold() != self._embedder.model_name.casefold():
            raise ModelMismatchError(info.model, info.dimension, self._embedder.model_name)
        if not query.strip():
            return []
        embedding = self._embedder.embed_query(normalize_unicode(query))
        return self._repository.search_vector(embedding, k, document_ids)
