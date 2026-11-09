"""Creates the MCP server, registers tools and prompts, and runs stdio."""

import logging
import sys
from collections.abc import Mapping
from contextlib import closing, redirect_stdout
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
import mcp.types as mcp_types
from mcp import MCPError
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server

from docsearch import __version__
from docsearch.config import Settings
from docsearch.embedding.embedder import Embedder, FastEmbedEmbedder
from docsearch.errors import DocsearchError
from docsearch.prompts import PROMPTS
from docsearch.store.database import open_existing
from docsearch.store.repository import Repository
from docsearch.tools import TOOLS
from docsearch.tools.base import ToolContext

logger = logging.getLogger(__name__)

_INSTRUCTIONS = (
    "Searches the user's own indexed PDF documents. Cite the file name and page for every "
    "claim based on the results, exactly as each result label gives them, including both the "
    "printed page and the PDF page where a label shows both."
)


def execute_tool(
    name: str, arguments: Mapping[str, Any], db_path: Path, embedder: Embedder
) -> mcp_types.CallToolResult:
    """Run one tool call on its own connection, turning failures into error results.

    The SDK does not do this for the low-level server, and a model can only recover from
    a failure it can read.
    """
    tool = next((tool for tool in TOOLS if tool.name == name), None)
    if tool is None:
        return _text_result(f"Unknown tool: {name}", is_error=True)
    try:
        # One connection per call, since calls run on worker threads and an index created
        # after the server started must be picked up.
        with closing(open_existing(db_path)) as connection:
            context = ToolContext(repository=Repository(connection), embedder=embedder)
            return _text_result(tool.run(context, arguments))
    except DocsearchError as exc:
        return _text_result(str(exc), is_error=True)
    except Exception:
        logger.exception("Tool %s failed", name)
        return _text_result(f"{name} failed unexpectedly. See the server log.", is_error=True)


def _text_result(text: str, *, is_error: bool = False) -> mcp_types.CallToolResult:
    content = mcp_types.TextContent(type="text", text=text)
    return mcp_types.CallToolResult(content=[content], is_error=is_error)


def render_prompt(name: str, arguments: Mapping[str, str]) -> mcp_types.GetPromptResult:
    """Render a prompt template, raising a protocol error for invalid requests."""
    prompt = next((prompt for prompt in PROMPTS if prompt.name == name), None)
    if prompt is None:
        raise MCPError(mcp_types.INVALID_PARAMS, f"Unknown prompt: {name}")
    missing = [
        argument.name
        for argument in prompt.arguments
        if argument.required and not arguments.get(argument.name, "").strip()
    ]
    if missing:
        raise MCPError(mcp_types.INVALID_PARAMS, f"Missing arguments: {', '.join(missing)}")
    content = mcp_types.TextContent(type="text", text=prompt.render(arguments))
    return mcp_types.GetPromptResult(
        description=prompt.description,
        messages=[mcp_types.PromptMessage(role="user", content=content)],
    )


def create_server(settings: Settings) -> Server[Any]:
    """Build the server; nothing slow happens until a tool needs the embedding model."""
    embedder = FastEmbedEmbedder(settings.model, settings.model_cache_dir, local_files_only=True)

    async def list_tools(
        _context: ServerRequestContext[Any], _params: mcp_types.PaginatedRequestParams | None
    ) -> mcp_types.ListToolsResult:
        return mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(
                    name=tool.name, description=tool.description, input_schema=tool.input_schema
                )
                for tool in TOOLS
            ]
        )

    async def call_tool(
        _context: ServerRequestContext[Any], params: mcp_types.CallToolRequestParams
    ) -> mcp_types.CallToolResult:
        # Searching and loading the model block, which must not stall the protocol loop.
        return await anyio.to_thread.run_sync(
            execute_tool, params.name, params.arguments or {}, settings.db_path, embedder
        )

    async def list_prompts(
        _context: ServerRequestContext[Any], _params: mcp_types.PaginatedRequestParams | None
    ) -> mcp_types.ListPromptsResult:
        return mcp_types.ListPromptsResult(
            prompts=[
                mcp_types.Prompt(
                    name=prompt.name,
                    description=prompt.description,
                    arguments=[
                        mcp_types.PromptArgument(
                            name=argument.name,
                            description=argument.description,
                            required=argument.required,
                        )
                        for argument in prompt.arguments
                    ],
                )
                for prompt in PROMPTS
            ]
        )

    async def get_prompt(
        _context: ServerRequestContext[Any], params: mcp_types.GetPromptRequestParams
    ) -> mcp_types.GetPromptResult:
        return render_prompt(params.name, params.arguments or {})

    return Server(
        "docsearch",
        version=__version__,
        instructions=_INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_prompts=list_prompts,
        on_get_prompt=get_prompt,
    )


def serve(settings: Settings) -> None:
    """Run the server over stdio until the client disconnects."""
    server = create_server(settings)

    async def run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            # A stray print would otherwise sit in the stdout buffer and reach the protocol
            # stream when the interpreter flushes it at exit.
            with redirect_stdout(sys.stderr):
                options = server.create_initialization_options()
                await server.run(read_stream, write_stream, options)

    anyio.run(run)
