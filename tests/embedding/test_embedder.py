import sys
import types
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import pytest

from docsearch.config import DEFAULT_MODEL
from docsearch.embedding.embedder import Embedder, FastEmbedEmbedder
from docsearch.errors import EmbeddingError, ModelUnavailableError
from tests.fakes import FAKE_DIMENSION, FakeEmbedder


class StubVector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return self._values


class StubTextEmbedding:
    """Records how fastembed is used, without loading anything."""

    instances: ClassVar[list["StubTextEmbedding"]] = []
    load_error: ClassVar[Exception | None] = None

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        if self.load_error is not None:
            raise self.load_error
        self.model_name = model_name
        self.kwargs = kwargs
        self.queries: list[str] = []
        self.passages: list[str] = []
        self.batch_sizes: list[int] = []
        StubTextEmbedding.instances.append(self)

    def query_embed(self, query: Iterable[str]) -> Iterator[StubVector]:
        for text in query:
            self.queries.append(text)
            yield StubVector([float(len(text)), 0.5])

    def passage_embed(self, texts: Iterable[str], batch_size: int = 256) -> Iterator[StubVector]:
        self.batch_sizes.append(batch_size)
        for text in texts:
            self.passages.append(text)
            yield StubVector([float(len(text)), 0.5])

    @classmethod
    def list_supported_models(cls) -> list[dict[str, Any]]:
        return [{"model": "known/model", "dim": 7}]


@pytest.fixture
def stub_fastembed(monkeypatch: pytest.MonkeyPatch) -> type[StubTextEmbedding]:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = StubTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    monkeypatch.setattr(StubTextEmbedding, "instances", [])
    monkeypatch.setattr(StubTextEmbedding, "load_error", None)
    return StubTextEmbedding


def test_creating_an_embedder_loads_nothing(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder: Embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=False)

    assert embedder.model_name == "known/model"
    assert stub_fastembed.instances == []


def test_dimension_does_not_load_the_model(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    assert FastEmbedEmbedder("known/model", tmp_path, local_files_only=False).dimension == 7
    assert stub_fastembed.instances == []


def test_unsupported_model_is_reported(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    with pytest.raises(ModelUnavailableError, match="not supported"):
        _ = FastEmbedEmbedder("unknown/model", tmp_path, local_files_only=False).dimension


def test_model_loads_once_with_explicit_cache_dir(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=False)

    embedder.embed_query("one")
    embedder.embed_query("two")

    [model] = stub_fastembed.instances
    assert model.model_name == "known/model"
    assert model.kwargs == {"cache_dir": str(tmp_path), "local_files_only": False}


def test_concurrent_first_use_loads_the_model_once(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=False)

    with ThreadPoolExecutor(max_workers=8) as pool:
        vectors = list(pool.map(embedder.embed_query, ["q"] * 8))

    assert len(stub_fastembed.instances) == 1
    assert vectors == [[1.0, 0.5]] * 8


def test_vectors_are_plain_floats(stub_fastembed: type[StubTextEmbedding], tmp_path: Path) -> None:
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=False)

    assert embedder.embed_query("abc") == [3.0, 0.5]
    assert embedder.embed_passages(["abcd", "ab"]) == [[4.0, 0.5], [2.0, 0.5]]


def test_no_passages_skips_loading(stub_fastembed: type[StubTextEmbedding], tmp_path: Path) -> None:
    assert (
        FastEmbedEmbedder("known/model", tmp_path, local_files_only=False).embed_passages([]) == []
    )
    assert stub_fastembed.instances == []


def test_models_without_prefixes_get_unchanged_text(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedEmbedder(DEFAULT_MODEL, tmp_path, local_files_only=False)

    embedder.embed_query("question")
    embedder.embed_passages(["passage"])

    [model] = stub_fastembed.instances
    assert model.queries == ["question"]
    assert model.passages == ["passage"]
    assert model.batch_sizes == [32]


def test_e5_models_get_query_and_passage_prefixes(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedEmbedder("intfloat/multilingual-e5-large", tmp_path, local_files_only=False)

    embedder.embed_query("question")
    embedder.embed_passages(["text"])

    [model] = stub_fastembed.instances
    assert model.queries == ["query: question"]
    assert model.passages == ["passage: text"]


def test_prefix_lookup_ignores_case_like_fastembed_does(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    embedder = FastEmbedEmbedder("intfloat/Multilingual-E5-Large", tmp_path, local_files_only=False)

    embedder.embed_query("question")

    assert stub_fastembed.instances[0].queries == ["query: question"]


def test_dimension_lookup_ignores_case_like_fastembed_does(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    assert FastEmbedEmbedder("KNOWN/model", tmp_path, local_files_only=False).dimension == 7


def test_local_files_only_reaches_fastembed(
    stub_fastembed: type[StubTextEmbedding], tmp_path: Path
) -> None:
    FastEmbedEmbedder("known/model", tmp_path, local_files_only=True).embed_query("question")

    assert stub_fastembed.instances[0].kwargs["local_files_only"] is True


def test_failed_load_is_retried_on_next_use(
    stub_fastembed: type[StubTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=True)
    monkeypatch.setattr(stub_fastembed, "load_error", ValueError("missing"))
    with pytest.raises(ModelUnavailableError):
        embedder.embed_query("question")

    monkeypatch.setattr(stub_fastembed, "load_error", None)

    assert embedder.embed_query("abc") == [3.0, 0.5]


@pytest.mark.parametrize("error", [OSError("read-only"), RuntimeError("damaged model")])
def test_other_load_failures_are_reported_with_their_cause(
    stub_fastembed: type[StubTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: Exception,
) -> None:
    monkeypatch.setattr(stub_fastembed, "load_error", error)
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=True)

    with pytest.raises(ModelUnavailableError, match=str(error)):
        embedder.embed_query("question")


def test_missing_local_model_points_to_ingest(
    stub_fastembed: type[StubTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(stub_fastembed, "load_error", ValueError("Could not load model"))
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=True)

    with pytest.raises(ModelUnavailableError, match="docsearch ingest"):
        embedder.embed_query("question")


def test_download_failure_keeps_the_cause(
    stub_fastembed: type[StubTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(stub_fastembed, "load_error", ValueError("no connection"))

    with pytest.raises(ModelUnavailableError, match="no connection"):
        FastEmbedEmbedder("known/model", tmp_path, local_files_only=False).embed_query("question")


def test_failure_while_embedding_is_reported_with_its_cause(
    stub_fastembed: type[StubTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(_self: StubTextEmbedding, *_args: Any, **_kwargs: Any) -> Iterator[StubVector]:
        raise RuntimeError("out of memory")
        yield

    monkeypatch.setattr(stub_fastembed, "query_embed", fail)
    monkeypatch.setattr(stub_fastembed, "passage_embed", fail)
    embedder = FastEmbedEmbedder("known/model", tmp_path, local_files_only=False)

    with pytest.raises(EmbeddingError, match="out of memory"):
        embedder.embed_query("question")
    with pytest.raises(EmbeddingError, match="out of memory"):
        embedder.embed_passages(["text"])


def test_fake_embedder_implements_the_protocol_deterministically() -> None:
    embedder: Embedder = FakeEmbedder()

    first = embedder.embed_query("relational databases")
    assert first == embedder.embed_query("relational databases")
    assert len(first) == FAKE_DIMENSION
    assert embedder.embed_passages(["relational databases"]) == [first]
    assert first != embedder.embed_query("something else entirely")
