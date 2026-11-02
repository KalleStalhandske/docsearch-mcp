import pytest

from docsearch.errors import DocumentNotFoundError, ModelMismatchError
from docsearch.retrieval.vector import VectorRetriever
from docsearch.store.repository import Repository
from tests.fakes import FakeEmbedder


def test_closest_chunk_ranks_first(indexed: Repository, embedder: FakeEmbedder) -> None:
    results = VectorRetriever(indexed, embedder).search(
        "Pipelining splits instruction execution into separate stages.", 3
    )

    assert results[0].chunk.file_name == "processors.pdf"
    assert results[0].score == pytest.approx(1.0)
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_k_limits_results(indexed: Repository, embedder: FakeEmbedder) -> None:
    assert len(VectorRetriever(indexed, embedder).search("anything", 2)) == 2


def test_document_filter_still_returns_k_results(
    indexed: Repository, embedder: FakeEmbedder
) -> None:
    results = VectorRetriever(indexed, embedder).search(
        "Pipelining splits instruction execution", 3, document="databases"
    )

    assert [r.chunk.file_name for r in results] == ["databases.pdf"] * 3


def test_unknown_document_filter_is_an_error_before_embedding(
    indexed: Repository, embedder: FakeEmbedder
) -> None:
    with pytest.raises(DocumentNotFoundError):
        VectorRetriever(indexed, embedder).search("query", 3, document="missing")

    assert embedder.query_count == 0


def test_index_built_with_another_model_is_refused_before_embedding(indexed: Repository) -> None:
    other = FakeEmbedder(model_name="other/model")

    with pytest.raises(ModelMismatchError, match="--rebuild"):
        VectorRetriever(indexed, other).search("query", 3)

    assert other.query_count == 0


def test_model_comparison_ignores_case_like_fastembed_does(indexed: Repository) -> None:
    results = VectorRetriever(indexed, FakeEmbedder(model_name="FAKE/Model")).search("query", 1)

    assert len(results) == 1


@pytest.mark.parametrize("query", ["", "   "])
def test_blank_query_returns_nothing_without_embedding(
    indexed: Repository, embedder: FakeEmbedder, query: str
) -> None:
    assert VectorRetriever(indexed, embedder).search(query, 3) == []
    assert embedder.query_count == 0


def test_index_without_embeddings_returns_nothing(blank_repository: Repository) -> None:
    embedder = FakeEmbedder()

    assert VectorRetriever(blank_repository, embedder).search("query", 3) == []
    assert embedder.query_count == 0


def test_query_is_normalized_like_the_indexed_text(indexed: Repository) -> None:
    received: list[str] = []

    class Recording(FakeEmbedder):
        def embed_query(self, text: str) -> list[float]:
            received.append(text)
            return super().embed_query(text)

    VectorRetriever(indexed, Recording()).search("o\u0308\ufb01", 1)

    assert received == ["öfi"]


def test_blank_query_is_still_refused_on_a_model_mismatch(indexed: Repository) -> None:
    with pytest.raises(ModelMismatchError):
        VectorRetriever(indexed, FakeEmbedder(model_name="other/model")).search(" ", 3)


@pytest.mark.parametrize("k", [0, 5000])
def test_invalid_k_is_rejected(indexed: Repository, embedder: FakeEmbedder, k: int) -> None:
    with pytest.raises(ValueError, match="k must be"):
        VectorRetriever(indexed, embedder).search("query", k)
