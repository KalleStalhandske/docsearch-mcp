from datetime import UTC, datetime

import pytest

from docsearch.store.models import EmbeddingInfo, NewChunk, NewDocument, NewPage
from docsearch.store.repository import Repository
from tests.fakes import FakeEmbedder

DOCUMENTS = {
    "databases.pdf": [
        "Boyce-Codd normal form is stricter than third normal form.",
        "A transaction keeps data consistent when several clients write.",
        "Hashing maps keys to buckets for fast lookups.",
    ],
    "processors.pdf": [
        "Pipelining splits instruction execution into separate stages.",
        "Branch prediction reduces the cost of pipeline stalls.",
    ],
    "svenska.pdf": [
        "Normalisering minskar redundans i tabeller för relationsdatabaser.",
    ],
}


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def indexed(blank_repository: Repository, embedder: FakeEmbedder) -> Repository:
    blank_repository.set_embedding_info(
        EmbeddingInfo(model=embedder.model_name, dimension=embedder.dimension)
    )
    for file_name, texts in DOCUMENTS.items():
        vectors = embedder.embed_passages(texts)
        blank_repository.save_document(
            NewDocument(
                path=f"/docs/{file_name}",
                file_name=file_name,
                title=file_name.removesuffix(".pdf").title(),
                content_hash=file_name,
                page_count=len(texts),
                ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
                pages=[NewPage(page_number=i, text=t) for i, t in enumerate(texts, start=1)],
                chunks=[
                    NewChunk(page_number=i + 1, chunk_index=i, text=text, embedding=vector)
                    for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
                ],
            )
        )
    embedder.passage_count = 0
    return blank_repository
