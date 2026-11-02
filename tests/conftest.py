import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from docsearch.store.database import open_for_writing
from docsearch.store.models import EmbeddingInfo
from docsearch.store.repository import Repository

TEST_DIMENSION = 4


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("integration"):
        return

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "docsearch.db"


@pytest.fixture
def repository(db_path: Path) -> Iterator[Repository]:
    connection = open_for_writing(db_path)
    repo = Repository(connection)
    repo.set_embedding_info(EmbeddingInfo(model="fake/model", dimension=TEST_DIMENSION))
    yield repo
    connection.close()
