"""Deterministic stand-ins for components that would need a real model."""

import hashlib
import math
import re
from collections.abc import Sequence

FAKE_MODEL = "fake/model"
FAKE_DIMENSION = 32


class FakeEmbedder:
    """Hashes words into a bag-of-words vector, so that texts sharing words are similar."""

    def __init__(self, model_name: str = FAKE_MODEL, dimension: int = FAKE_DIMENSION) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.query_count = 0
        self.passage_count = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.passage_count += len(texts)
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_count += 1
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for word in re.findall(r"\w+", text.casefold()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4]) % self._dimension] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
