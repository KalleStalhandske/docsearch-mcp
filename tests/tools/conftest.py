from pathlib import Path

import pytest

from docsearch.ingest.pipeline import IngestOptions, ingest
from docsearch.store.repository import Repository
from docsearch.tools.base import ToolContext
from tests.fakes import FakeEmbedder
from tests.pdf_factory import prose_pages, write_pdf


@pytest.fixture
def context(tmp_path: Path, blank_repository: Repository) -> ToolContext:
    docs = tmp_path / "docs"
    docs.mkdir()
    write_pdf(docs / "databases.pdf", prose_pages(3), title="Database Systems")
    write_pdf(docs / "gaps.pdf", [[["Text on the first page"]], [], [["Text on the third page"]]])
    embedder = FakeEmbedder()
    ingest(docs, blank_repository, embedder, IngestOptions(chunk_size=300, chunk_overlap=30))
    return ToolContext(repository=blank_repository, embedder=embedder)
