"""The shape every MCP tool shares."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, StringConstraints, ValidationError

from docsearch.embedding.embedder import Embedder
from docsearch.errors import InvalidToolInputError
from docsearch.store.repository import Repository

NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@dataclass(frozen=True)
class ToolContext:
    """What a tool handler may use; it never touches SQL or files directly."""

    repository: Repository
    embedder: Embedder


@dataclass(frozen=True)
class Tool[InputT: BaseModel]:
    """A tool: its name, description, validated input and handler."""

    name: str
    description: str
    input_model: type[InputT]
    handler: Callable[[ToolContext, InputT], str]

    @property
    def input_schema(self) -> dict[str, Any]:
        """Return the JSON schema advertised to MCP clients."""
        return self.input_model.model_json_schema()

    def run(self, context: ToolContext, arguments: Mapping[str, Any]) -> str:
        """Validate the arguments and call the handler."""
        try:
            parsed = self.input_model.model_validate(dict(arguments))
        except ValidationError as exc:
            details = "; ".join(_describe(error) for error in exc.errors())
            raise InvalidToolInputError(f"Invalid input for {self.name}: {details}") from exc
        return self.handler(context, parsed)


def _describe(error: Mapping[str, Any]) -> str:
    location = ".".join(str(part) for part in error["loc"])
    return f"{location}: {error['msg']}"
