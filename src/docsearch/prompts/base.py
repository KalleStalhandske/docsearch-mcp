"""The shape every MCP prompt shares."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptArgument:
    """One argument a prompt template takes."""

    name: str
    description: str
    required: bool = True


@dataclass(frozen=True)
class Prompt:
    """A prompt: its name, description, arguments and template."""

    name: str
    description: str
    arguments: tuple[PromptArgument, ...]
    render: Callable[[Mapping[str, str]], str]
