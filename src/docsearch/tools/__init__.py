"""All MCP tools, registered in one place."""

from typing import Any

from docsearch.tools import get_page, list_documents, search_documents
from docsearch.tools.base import Tool

TOOLS: tuple[Tool[Any], ...] = (
    search_documents.TOOL,
    list_documents.TOOL,
    get_page.TOOL,
)
