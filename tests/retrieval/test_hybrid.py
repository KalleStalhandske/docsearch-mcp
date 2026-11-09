import pytest

from docsearch.errors import ModelMismatchError, ModelUnavailableError
from docsearch.retrieval import build_retriever
from docsearch.retrieval.base import Retriever, SearchResult, Strategy
from docsearch.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from docsearch.retrieval.keyword import KeywordRetriever
from docsearch.retrieval.vector import VectorRetriever
from docsearch.store.models import ChunkRecord
from docsearch.store.repository import Repository
from tests.fakes import FakeEmbedder


def result(chunk_id: int, score: float = 1.0) -> SearchResult:
    return SearchResult(
        chunk=ChunkRecord(
            id=chunk_id,
            document_id=1,
            file_path="/d/a.pdf",
            file_name="a.pdf",
            title="A",
            page_number=1,
            page_label=None,
            chunk_index=chunk_id,
            text=f"chunk {chunk_id}",
        ),
        score=score,
    )


def ids(results: list[SearchResult]) -> list[int]:
    return [r.chunk.id for r in results]


def test_scores_are_summed_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion([[result(1), result(2)], [result(2)]], k=2, constant=10)

    assert ids(fused) == [2, 1]
    assert fused[0].score == pytest.approx(1 / 12 + 1 / 11)
    assert fused[1].score == pytest.approx(1 / 11)


def test_chunk_in_both_lists_beats_a_top_rank_in_one() -> None:
    fused = reciprocal_rank_fusion([[result(1), result(2)], [result(3), result(2)]], k=3)

    assert ids(fused)[0] == 2


def test_raw_scores_are_ignored() -> None:
    fused = reciprocal_rank_fusion([[result(1, 0.001), result(2, 999.0)]], k=2)

    assert ids(fused) == [1, 2]


def test_ties_are_broken_deterministically_by_chunk_id() -> None:
    fused = reciprocal_rank_fusion([[result(5)], [result(2)]], k=2)

    assert ids(fused) == [2, 5]


def test_fusion_limits_to_k_and_handles_empty_lists() -> None:
    assert ids(reciprocal_rank_fusion([[result(1), result(2)], []], k=1)) == [1]
    assert reciprocal_rank_fusion([[], []], k=3) == []
    assert reciprocal_rank_fusion([], k=3) == []


class Fixed:
    def __init__(self, *chunk_ids: int) -> None:
        self._results = [result(chunk_id) for chunk_id in chunk_ids]

    def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
        return self._results[:k]


def test_results_from_every_retriever_are_included() -> None:
    retrievers: list[Retriever] = [Fixed(1, 2), Fixed(3, 4)]

    assert ids(HybridRetriever(retrievers).search("query", 4)) == [1, 3, 2, 4]


def test_real_retrievers_combine_keyword_and_vector_results(
    indexed: Repository, embedder: FakeEmbedder
) -> None:
    results = build_retriever(Strategy.HYBRID, indexed, embedder).search("Pipelining", 5)

    assert results[0].chunk.file_name == "processors.pdf"
    assert len(results) == 5


def test_each_retriever_is_asked_for_more_candidates_than_results() -> None:
    requested: list[int] = []

    class Recording:
        def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
            requested.append(k)
            return []

    retrievers: list[Retriever] = [Recording(), Recording()]

    HybridRetriever(retrievers).search("query", 6)

    assert requested == [24, 24]


def test_candidate_pool_stays_within_what_the_backends_accept() -> None:
    requested: list[int] = []

    class Recording:
        def search(self, query: str, k: int, document: str | None = None) -> list[SearchResult]:
            requested.append(k)
            return []

    HybridRetriever([Recording()]).search("query", 2000)

    assert requested == [4096]


def test_unavailable_model_fails_hybrid_but_not_keyword(indexed: Repository) -> None:
    class Unavailable(FakeEmbedder):
        def embed_query(self, text: str) -> list[float]:
            raise ModelUnavailableError("Run docsearch ingest")

    embedder = Unavailable()

    with pytest.raises(ModelUnavailableError, match="docsearch ingest"):
        build_retriever(Strategy.HYBRID, indexed, embedder).search("normal", 5)
    assert build_retriever(Strategy.KEYWORD, indexed, embedder).search("normal", 5)


def test_document_filter_reaches_every_retriever(
    indexed: Repository, embedder: FakeEmbedder
) -> None:
    results = build_retriever(Strategy.HYBRID, indexed, embedder).search(
        "normal form", 5, document="databases"
    )

    assert {r.chunk.file_name for r in results} == {"databases.pdf"}


def test_model_mismatch_is_refused(indexed: Repository) -> None:
    other = FakeEmbedder(model_name="other/model")

    with pytest.raises(ModelMismatchError):
        build_retriever(Strategy.HYBRID, indexed, other).search("query", 5)


def test_invalid_k_is_rejected(indexed: Repository, embedder: FakeEmbedder) -> None:
    with pytest.raises(ValueError, match="k must be"):
        build_retriever(Strategy.HYBRID, indexed, embedder).search("query", 0)


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (Strategy.KEYWORD, KeywordRetriever),
        (Strategy.VECTOR, VectorRetriever),
        (Strategy.HYBRID, HybridRetriever),
    ],
)
def test_factory_builds_every_strategy(
    indexed: Repository, embedder: FakeEmbedder, strategy: Strategy, expected: type
) -> None:
    assert isinstance(build_retriever(strategy, indexed, embedder), expected)


def test_keyword_strategy_never_embeds(indexed: Repository, embedder: FakeEmbedder) -> None:
    build_retriever(Strategy.KEYWORD, indexed, embedder).search("normal", 5)

    assert embedder.query_count == 0


def test_searching_does_not_change_the_store(indexed: Repository, embedder: FakeEmbedder) -> None:
    before = indexed.get_stats()

    for strategy in Strategy:
        build_retriever(strategy, indexed, embedder).search("normal form", 5)

    assert indexed.get_stats() == before
