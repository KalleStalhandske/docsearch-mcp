"""Runs the real model, which may download about 1 GB. Enable with ``pytest -m integration``."""

import math
from collections.abc import Sequence
from pathlib import Path

import pytest

from docsearch.config import DEFAULT_MODEL, load_settings
from docsearch.embedding.embedder import FastEmbedEmbedder

pytestmark = pytest.mark.integration


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


@pytest.fixture(scope="module")
def embedder() -> FastEmbedEmbedder:
    cache_dir: Path = load_settings().model_cache_dir
    return FastEmbedEmbedder(DEFAULT_MODEL, cache_dir, local_files_only=False)


def test_default_model_is_supported_and_has_expected_dimension(
    embedder: FastEmbedEmbedder,
) -> None:
    vector = embedder.embed_query("Vad är en primärnyckel?")

    assert embedder.dimension == 768
    assert len(vector) == embedder.dimension


def test_swedish_query_is_closest_to_the_english_passage_on_the_same_topic(
    embedder: FastEmbedEmbedder,
) -> None:
    query = embedder.embed_query("Vad är skillnaden mellan 3NF och BCNF?")
    related, unrelated = embedder.embed_passages(
        [
            "Boyce-Codd normal form is a stricter version of third normal form.",
            "Sourdough bread needs a long fermentation at room temperature.",
        ]
    )

    assert cosine(query, related) > cosine(query, unrelated)
