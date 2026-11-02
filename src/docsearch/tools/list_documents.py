"""The list_documents tool."""

from pydantic import BaseModel, ConfigDict

from docsearch.formatting import format_documents
from docsearch.tools.base import Tool, ToolContext


class ListDocumentsInput(BaseModel):
    """Input of the list_documents tool, which takes no arguments."""

    model_config = ConfigDict(extra="forbid")


def _handle(context: ToolContext, _arguments: ListDocumentsInput) -> str:
    return format_documents(context.repository.list_documents())


TOOL = Tool(
    name="list_documents",
    description=(
        "List the indexed documents with their id, file name, title, page count, chunk count "
        "and when they were ingested."
    ),
    input_model=ListDocumentsInput,
    handler=_handle,
)
