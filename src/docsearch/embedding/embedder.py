"""The Embedder protocol and its fastembed implementation."""

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

from docsearch.errors import EmbeddingError, ModelUnavailableError

if TYPE_CHECKING:
    from fastembed import TextEmbedding

_BATCH_SIZE = 32


class _Prefixes(NamedTuple):
    query: str
    passage: str


_NO_PREFIXES = _Prefixes(query="", passage="")
# Keys are casefolded because fastembed matches model names case-insensitively.
_MODEL_PREFIXES = {
    "intfloat/multilingual-e5-large": _Prefixes(query="query: ", passage="passage: "),
}


class Embedder(Protocol):
    """Turns text into vectors for the index and for queries."""

    @property
    def model_name(self) -> str:
        """Name recorded in the index, used to detect a model change."""
        ...

    @property
    def dimension(self) -> int:
        """Length of the vectors this embedder produces."""
        ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document text for storage in the index."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        ...


class FastEmbedEmbedder:
    """Embeds text with fastembed, loading the model on first use.

    fastembed is imported lazily because importing ONNX Runtime and loading the model take
    seconds, which must not delay MCP initialization. With ``local_files_only`` the model is
    never downloaded, which is how the server runs; downloads belong to ingestion.
    """

    def __init__(self, model_name: str, cache_dir: Path, *, local_files_only: bool) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._prefixes = _MODEL_PREFIXES.get(model_name.casefold(), _NO_PREFIXES)
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        """Name recorded in the index, used to detect a model change."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Look up the vector length without loading the model."""
        for description in _text_embedding_class().list_supported_models():
            if str(description["model"]).casefold() == self._model_name.casefold():
                return int(description["dim"])
        raise ModelUnavailableError(
            f"{self._model_name} is not supported by the installed fastembed version."
        )

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document text for storage in the index."""
        if not texts:
            return []
        prefixed = [f"{self._prefixes.passage}{text}" for text in texts]
        model = self._load()
        # ONNX Runtime raises its own exception types, for example when out of memory.
        try:
            vectors = model.passage_embed(prefixed, batch_size=_BATCH_SIZE)
            return [vector.tolist() for vector in vectors]
        except Exception as exc:
            raise EmbeddingError(f"Embedding with {self._model_name} failed: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        model = self._load()
        try:
            [vector] = model.query_embed([f"{self._prefixes.query}{text}"])
            result: list[float] = vector.tolist()
        except Exception as exc:
            raise EmbeddingError(f"Embedding with {self._model_name} failed: {exc}") from exc
        return result

    def _load(self) -> "TextEmbedding":
        # Concurrent tool calls must not load the model twice, since loading is slow and
        # memory-heavy. A failed load is not cached, so a running server recovers once
        # the model has been downloaded.
        with self._lock:
            if self._model is None:
                self._model = self._create_model()
            return self._model

    def _create_model(self) -> "TextEmbedding":
        try:
            return _text_embedding_class()(
                self._model_name,
                cache_dir=str(self._cache_dir),
                local_files_only=self._local_files_only,
            )
        # Besides ValueError and OSError, ONNX Runtime raises its own exception types for
        # a damaged model, and every one of them means the model cannot be used.
        except Exception as exc:
            raise ModelUnavailableError(self._unavailable_message(exc)) from exc

    def _unavailable_message(self, exc: Exception) -> str:
        if self._local_files_only:
            return (
                f"Could not load the embedding model {self._model_name} from "
                f"{self._cache_dir}: {exc}. Run `docsearch ingest <path>` to download it."
            )
        return f"Could not load the embedding model {self._model_name}: {exc}"


def _text_embedding_class() -> "type[TextEmbedding]":
    # Importing fastembed pulls in ONNX Runtime, which must not delay MCP initialization.
    from fastembed import TextEmbedding  # noqa: PLC0415

    return TextEmbedding
