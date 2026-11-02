"""Settings resolved from defaults, environment variables and CLI flags."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from docsearch.errors import ConfigurationError

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150

_ENV_TO_FIELD = {
    "DOCSEARCH_DATA_DIR": "data_dir",
    "DOCSEARCH_MODEL": "model",
    "DOCSEARCH_CHUNK_SIZE": "chunk_size",
    "DOCSEARCH_CHUNK_OVERLAP": "chunk_overlap",
}
_FIELD_TO_ENV = {field: var for var, field in _ENV_TO_FIELD.items()}


class Settings(BaseModel):
    """Validated application settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_dir: Path
    model: str = Field(default=DEFAULT_MODEL, min_length=1)
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0)

    @field_validator("data_dir", mode="before")
    @classmethod
    def _absolute_data_dir(cls, value: object) -> Path:
        # Path("") means the working directory, and a relative path would let the
        # ingest command and the server silently use different indexes. Claude Desktop
        # launches the server without a shell, so "~" must be expanded here.
        if not isinstance(value, str | Path) or not str(value):
            raise ValueError("must be a non-empty path")
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError("must be an absolute path")
        return path

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def db_path(self) -> Path:
        """Location of the SQLite index."""
        return self.data_dir / "docsearch.db"

    @property
    def model_cache_dir(self) -> Path:
        """Location of the downloaded embedding models."""
        return self.data_dir / "models"


def default_data_dir(env: Mapping[str, str]) -> Path:
    """Return the XDG data directory for docsearch."""
    xdg_data_home = Path(env.get("XDG_DATA_HOME", ""))
    # The XDG specification requires relative values to be ignored.
    base = xdg_data_home if xdg_data_home.is_absolute() else Path.home() / ".local" / "share"
    return base / "docsearch"


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    data_dir: Path | None = None,
    model: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> Settings:
    """Build settings, with non-None arguments taking precedence over the environment."""
    environment = os.environ if env is None else env
    values: dict[str, Any] = {
        field: environment[var] for var, field in _ENV_TO_FIELD.items() if var in environment
    }
    overrides = {
        "data_dir": data_dir,
        "model": model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    values |= {field: value for field, value in overrides.items() if value is not None}
    try:
        values.setdefault("data_dir", default_data_dir(environment))
        return Settings(**values)
    except RuntimeError as exc:
        raise ConfigurationError(
            "Could not determine the home directory. Set DOCSEARCH_DATA_DIR."
        ) from exc
    except ValidationError as exc:
        details = "; ".join(_describe(error) for error in exc.errors())
        raise ConfigurationError(f"Invalid configuration: {details}") from exc


def _describe(error: Mapping[str, Any]) -> str:
    message = str(error["msg"]).removeprefix("Value error, ")
    location = error["loc"]
    if not location:
        return message
    field = str(location[0])
    return f"{_FIELD_TO_ENV.get(field, field)}: {message}"
