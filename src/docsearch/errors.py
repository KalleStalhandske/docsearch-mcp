"""Errors whose messages are meant to be shown directly to the user."""

from pathlib import Path


class DocsearchError(Exception):
    """Base class for expected failures with a user-facing message."""


class ConfigurationError(DocsearchError):
    """A setting from the environment or the command line is invalid."""


class ExtensionLoadError(DocsearchError):
    """SQLite extension loading is unavailable or sqlite-vec failed to load."""


class IndexNotFoundError(DocsearchError):
    """No index exists yet at the configured location."""

    def __init__(self, db_path: Path) -> None:
        super().__init__(
            f"No index found at {db_path}. Run `docsearch ingest <path>` to index your documents."
        )


class SchemaVersionError(DocsearchError):
    """The database was created by an incompatible version of docsearch."""


class CorruptIndexError(DocsearchError):
    """The index file exists but is not a usable SQLite database."""


class ModelMismatchError(DocsearchError):
    """The index was built with a different embedding model than the configured one."""

    def __init__(self, indexed_model: str, indexed_dim: int, configured_model: str) -> None:
        super().__init__(
            f"The index was built with {indexed_model} ({indexed_dim} dimensions), but the "
            f"configured model is {configured_model}. Re-ingest with "
            "`docsearch ingest <path> --rebuild`, or configure the original model."
        )


class ChunkSettingsMismatchError(DocsearchError):
    """The index was built with different chunk settings than the configured ones."""

    def __init__(
        self, indexed_size: int, indexed_overlap: int, configured_size: int, configured_overlap: int
    ) -> None:
        super().__init__(
            f"The index was built with chunk size {indexed_size} and overlap {indexed_overlap}, "
            f"but the configured values are {configured_size} and {configured_overlap}. "
            "Re-ingest with `docsearch ingest <path> --rebuild`, or configure the original values."
        )


class ModelUnavailableError(DocsearchError):
    """The embedding model is unsupported or missing from the local cache."""


class EmbeddingError(DocsearchError):
    """The embedding model was loaded but failed while embedding text."""


class DocumentNotFoundError(DocsearchError):
    """No indexed document matches the given reference."""


class AmbiguousDocumentError(DocsearchError):
    """A document reference matches more than one indexed document."""


class PageNotFoundError(DocsearchError):
    """The requested page does not exist or has no extractable text."""


class IngestPathError(DocsearchError):
    """The path given to the ingest command is missing, unreadable or unsupported."""


class ParseError(DocsearchError):
    """A document could not be read, for example because it is corrupt or encrypted."""


class InvalidToolInputError(DocsearchError):
    """The arguments of a tool call failed validation."""
