import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import anyio
import mcp.types as mcp_types
import pytest
from mcp import Client, MCPError

import docsearch.server
from docsearch.config import DEFAULT_MODEL, Settings
from docsearch.ingest.pipeline import IngestOptions, ingest
from docsearch.server import create_server, execute_tool, render_prompt
from docsearch.store.database import open_for_writing
from docsearch.store.models import EmbeddingInfo
from docsearch.store.repository import Repository
from tests.fakes import FAKE_MODEL, FakeEmbedder
from tests.pdf_factory import prose_pages, write_pdf


def text_of(result: mcp_types.CallToolResult) -> str:
    [content] = result.content
    assert isinstance(content, mcp_types.TextContent)
    return content.text


@pytest.fixture
def indexed_db(tmp_path: Path, db_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    write_pdf(docs / "databases.pdf", prose_pages(3))
    connection = open_for_writing(db_path)
    ingest(
        docs,
        Repository(connection),
        FakeEmbedder(),
        IngestOptions(chunk_size=300, chunk_overlap=30),
    )
    connection.close()
    return db_path


def test_tool_output_is_returned_as_text(indexed_db: Path) -> None:
    result = execute_tool("list_documents", {}, indexed_db, FakeEmbedder())

    assert not result.is_error
    assert "databases.pdf" in text_of(result)


def test_missing_index_tells_the_user_to_ingest(db_path: Path) -> None:
    result = execute_tool("list_documents", {}, db_path, FakeEmbedder())

    assert result.is_error
    assert "docsearch ingest" in text_of(result)
    assert not db_path.exists()


def test_index_created_after_startup_is_picked_up(db_path: Path) -> None:
    embedder = FakeEmbedder()
    assert execute_tool("list_documents", {}, db_path, embedder).is_error

    open_for_writing(db_path).close()

    assert not execute_tool("list_documents", {}, db_path, embedder).is_error


def test_invalid_input_is_an_error_result(indexed_db: Path) -> None:
    result = execute_tool("search_documents", {"query": ""}, indexed_db, FakeEmbedder())

    assert result.is_error
    assert "query" in text_of(result)


def test_unknown_tool_is_an_error_result(indexed_db: Path) -> None:
    result = execute_tool("delete_everything", {}, indexed_db, FakeEmbedder())

    assert result.is_error
    assert "delete_everything" in text_of(result)


def test_unexpected_failure_is_an_error_result_without_details(indexed_db: Path) -> None:
    class Broken(FakeEmbedder):
        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("secret internal detail")

    result = execute_tool("search_documents", {"query": "q"}, indexed_db, Broken())

    assert result.is_error
    assert "secret" not in text_of(result)
    assert "server log" in text_of(result)


def test_prompt_is_rendered_as_a_user_message() -> None:
    result = render_prompt("ask_documents", {"question": "Vad är 3NF?"})

    [message] = result.messages
    assert message.role == "user"
    assert isinstance(message.content, mcp_types.TextContent)
    assert "Vad är 3NF?" in message.content.text


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("ask_documents", {}, "question"),
        ("ask_documents", {"question": "  "}, "question"),
        ("unknown", {}, "unknown"),
    ],
)
def test_invalid_prompt_requests_are_protocol_errors(
    name: str, arguments: dict[str, str], expected: str
) -> None:
    with pytest.raises(MCPError, match=expected):
        render_prompt(name, arguments)


def test_client_sees_tools_and_prompts_through_the_protocol(tmp_path: Path) -> None:
    server = create_server(Settings(data_dir=tmp_path))

    async def exercise() -> None:
        async with Client(server) as client:
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == [
                "search_documents",
                "list_documents",
                "get_page",
            ]
            prompts = await client.list_prompts()
            [prompt] = prompts.prompts
            assert prompt.name == "ask_documents"
            assert prompt.arguments is not None
            assert prompt.arguments[0].required is True
            rendered = await client.get_prompt("ask_documents", {"question": "Vad?"})
            assert len(rendered.messages) == 1
            result = await client.call_tool("list_documents")
            assert result.is_error
            assert "docsearch ingest" in text_of(result)

    anyio.run(exercise)


@pytest.fixture
def embedder_arguments(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Make the server use the fake embedder, recording how it asked for the real one."""
    recorded: dict[str, Any] = {}

    def create(model_name: str, cache_dir: Path, *, local_files_only: bool) -> FakeEmbedder:
        recorded.update(cache_dir=cache_dir, local_files_only=local_files_only)
        return FakeEmbedder(model_name=model_name)

    monkeypatch.setattr(docsearch.server, "FastEmbedEmbedder", create)
    return recorded


def test_server_can_never_download_the_model(
    tmp_path: Path, embedder_arguments: dict[str, Any]
) -> None:
    settings = Settings(data_dir=tmp_path)

    create_server(settings)

    assert embedder_arguments == {
        "cache_dir": settings.model_cache_dir,
        "local_files_only": True,
    }


def test_tools_succeed_through_the_protocol_on_worker_threads(
    indexed_db: Path, embedder_arguments: dict[str, Any]
) -> None:
    server = create_server(Settings(data_dir=indexed_db.parent, model=FAKE_MODEL))
    outcomes: list[mcp_types.CallToolResult] = []

    async def search(client: Client, strategy: str) -> None:
        arguments = {"query": "transactions", "strategy": strategy}
        outcomes.append(await client.call_tool("search_documents", arguments))

    async def exercise() -> None:
        async with Client(server) as client:
            listed = await client.call_tool("list_documents")
            assert not listed.is_error
            assert "databases.pdf" in text_of(listed)
            async with anyio.create_task_group() as group:
                for strategy in ("keyword", "vector", "hybrid", "hybrid", "keyword", "vector"):
                    group.start_soon(search, client, strategy)

    anyio.run(exercise)

    assert len(outcomes) == 6
    for outcome in outcomes:
        assert not outcome.is_error
        assert "databases.pdf" in text_of(outcome)


def test_invalid_prompt_request_is_a_protocol_error_over_the_wire(tmp_path: Path) -> None:
    server = create_server(Settings(data_dir=tmp_path))

    async def exercise() -> None:
        async with Client(server) as client:
            with pytest.raises(MCPError, match="question"):
                await client.get_prompt("ask_documents", {})

    anyio.run(exercise)


SERVE_DIRECTLY = (
    "from docsearch.config import load_settings;"
    "from docsearch.server import serve;"
    "serve(load_settings())"
)
SERVE_THROUGH_CLI = "import sys; from docsearch.cli import main; sys.exit(main(['serve']))"


def talk_to_server_process(
    data_dir: Path, messages: list[dict[str, Any]], script: str = SERVE_DIRECTLY
) -> list[str]:
    """Send messages one at a time like a real client, and return every line of stdout."""
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        env={**os.environ, "DOCSEARCH_DATA_DIR": str(data_dir), "HF_HUB_OFFLINE": "1"},
    )
    assert process.stdin is not None
    assert process.stdout is not None
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    lines: list[str] = []
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            if "id" in message:
                lines.append(process.stdout.readline())
        process.stdin.close()
        lines.extend(process.stdout.read().splitlines())
        process.wait()
    finally:
        watchdog.cancel()
        process.kill()
        process.stdout.close()
    return lines


HANDSHAKE: list[dict[str, Any]] = [
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    },
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
]


@pytest.mark.parametrize("script", [SERVE_DIRECTLY, SERVE_THROUGH_CLI])
def test_stdout_of_a_real_process_carries_only_json_rpc(tmp_path: Path, script: str) -> None:
    lines = talk_to_server_process(
        tmp_path,
        [
            *HANDSHAKE,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_documents", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "search_documents", "arguments": {"query": "q"}},
            },
        ],
        script,
    )

    responses = [json.loads(line) for line in lines]
    assert [response["id"] for response in responses] == [1, 2, 3, 4]
    assert all(response["jsonrpc"] == "2.0" for response in responses)
    assert responses[0]["result"]["serverInfo"]["name"] == "docsearch"
    assert len(responses[1]["result"]["tools"]) == 3
    assert responses[2]["result"]["isError"] is True
    assert "docsearch ingest" in responses[2]["result"]["content"][0]["text"]
    assert responses[3]["result"]["isError"] is True


def call(request_id: int, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }


def test_successful_non_ascii_result_crosses_a_real_process(tmp_path: Path, db_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    write_pdf(docs / "räkna.pdf", [[["Text på svenska"]]])
    connection = open_for_writing(db_path)
    ingest(
        docs,
        Repository(connection),
        FakeEmbedder(),
        IngestOptions(chunk_size=300, chunk_overlap=30),
    )
    connection.close()

    lines = talk_to_server_process(
        db_path.parent,
        [
            *HANDSHAKE,
            call(2, "search_documents", {"query": "svenska", "strategy": "keyword"}),
        ],
    )

    result = json.loads(lines[1])["result"]
    assert result["isError"] is False
    assert "räkna.pdf" in result["content"][0]["text"]
    assert "på svenska" in result["content"][0]["text"]


def test_loading_the_embedding_stack_keeps_stdout_clean_and_never_downloads(
    db_path: Path,
) -> None:
    connection = open_for_writing(db_path)
    Repository(connection).set_embedding_info(EmbeddingInfo(model=DEFAULT_MODEL, dimension=768))
    connection.close()

    lines = talk_to_server_process(
        db_path.parent,
        [*HANDSHAKE, call(2, "search_documents", {"query": "q", "strategy": "vector"})],
    )

    assert len(lines) == 2
    result = json.loads(lines[1])["result"]
    assert result["isError"] is True
    assert "docsearch ingest" in result["content"][0]["text"]


def test_initialization_does_not_load_the_embedding_stack() -> None:
    script = (
        "import sys;"
        "from docsearch.config import load_settings;"
        "from docsearch.server import create_server;"
        "create_server(load_settings());"
        "heavy = {'fastembed', 'onnxruntime', 'pdfplumber'} & set(sys.modules);"
        "sys.exit(f'loaded {heavy}' if heavy else 0)"
    )

    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
