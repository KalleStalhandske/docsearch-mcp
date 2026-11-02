"""All MCP prompts, registered in one place."""

from docsearch.prompts import ask_documents
from docsearch.prompts.base import Prompt

PROMPTS: tuple[Prompt, ...] = (ask_documents.PROMPT,)
