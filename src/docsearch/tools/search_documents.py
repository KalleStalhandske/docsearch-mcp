"""The search_documents tool."""

from pydantic import BaseModel, ConfigDict, Field

from docsearch.formatting import format_nothing_searchable, format_results
from docsearch.retrieval import build_retriever
from docsearch.retrieval.base import Strategy
from docsearch.tools.base import NonBlankStr, Tool, ToolContext

DEFAULT_K = 6
MAX_K = 20


class SearchDocumentsInput(BaseModel):
    """Input of the search_documents tool."""

    model_config = ConfigDict(extra="forbid")

    query: NonBlankStr = Field(
        description="What to search for, in the language of the documents if known."
    )
    k: int = Field(default=DEFAULT_K, ge=1, le=MAX_K, description="Number of results to return.")
    document: NonBlankStr | None = Field(
        default=None,
        description=(
            "Only search one document, given by its id, or the documents whose file name "
            "or title contains this text."
        ),
    )
    strategy: Strategy = Field(
        default=Strategy.HYBRID,
        description=(
            "hybrid suits most questions, keyword suits exact terms and names, "
            "and vector suits questions phrased differently from the documents."
        ),
    )


def _handle(context: ToolContext, arguments: SearchDocumentsInput) -> str:
    retriever = build_retriever(arguments.strategy, context.repository, context.embedder)
    results = retriever.search(arguments.query, arguments.k, arguments.document)
    if not results and not _has_searchable_text(context, arguments.document):
        return format_nothing_searchable()
    return format_results(arguments.query, results)


def _has_searchable_text(context: ToolContext, document: str | None) -> bool:
    repository = context.repository
    documents = (
        repository.list_documents() if document is None else repository.find_documents(document)
    )
    return any(found.chunk_count > 0 for found in documents)


TOOL = Tool(
    name="search_documents",
    description=(
        "Search the user's indexed PDF documents and return the most relevant passages, each "
        "labeled with its file name and page. Cite the file name and page for every claim "
        "based on these results, exactly as the result label gives them; where a label shows "
        "both a printed page and a PDF page, cite both. Open the answer with the passage that "
        "states it most plainly, such as a definition. The documents may be in more than one "
        "language; if results are weak, search again with a rephrased or translated query."
    ),
    input_model=SearchDocumentsInput,
    handler=_handle,
)
