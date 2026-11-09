"""The get_page tool."""

from pydantic import BaseModel, ConfigDict, Field

from docsearch.errors import PageNotFoundError
from docsearch.formatting import format_count, format_page
from docsearch.tools.base import NonBlankStr, Tool, ToolContext


class GetPageInput(BaseModel):
    """Input of the get_page tool."""

    model_config = ConfigDict(extra="forbid")

    document: NonBlankStr = Field(
        description="Document id or file name, as shown by search_documents or list_documents."
    )
    page: int = Field(
        ge=1,
        description=(
            "PDF page number, counted from 1 at the start of the file. Search results give it "
            "after 'PDF p.' when the printed page number differs."
        ),
    )


def _handle(context: ToolContext, arguments: GetPageInput) -> str:
    document = context.repository.resolve_document(arguments.document)
    if arguments.page > document.page_count:
        raise PageNotFoundError(
            f"{document.file_name} has {format_count(document.page_count, 'page')}, "
            f"so there is no page {arguments.page}."
        )
    page = context.repository.get_page(document.id, arguments.page)
    if page is None:
        raise PageNotFoundError(
            f"Page {arguments.page} of {document.file_name} has no extractable text."
        )
    return format_page(document, page)


TOOL = Tool(
    name="get_page",
    description=(
        "Return the full cleaned text of one page of a document. Use this to read the context "
        "around a search result when a passage is cut off or unclear."
    ),
    input_model=GetPageInput,
    handler=_handle,
)
