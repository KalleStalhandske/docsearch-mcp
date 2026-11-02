"""Command line entry point with the ingest, serve, search and stats subcommands."""

import argparse
import logging
import os
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from docsearch import __version__
from docsearch.config import Settings, load_settings
from docsearch.embedding.embedder import FastEmbedEmbedder
from docsearch.errors import DocsearchError, IngestPathError
from docsearch.formatting import format_stats
from docsearch.retrieval.base import Strategy
from docsearch.server import serve
from docsearch.store.database import (
    check_extension_support,
    delete_index,
    open_existing,
    open_for_writing,
)
from docsearch.store.repository import Repository
from docsearch.tools import search_documents
from docsearch.tools.base import ToolContext

_EXIT_OK = 0
_EXIT_FAILURE = 1
_EXIT_INTERRUPTED = 130


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the exit code."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    arguments = _build_parser().parse_args(argv)
    try:
        check_extension_support()
        settings = load_settings(
            data_dir=arguments.data_dir,
            model=arguments.model,
            chunk_size=getattr(arguments, "chunk_size", None),
            chunk_overlap=getattr(arguments, "chunk_overlap", None),
        )
        exit_code: int = arguments.run(arguments, settings)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader of the output is gone, as with `docsearch search q | head -1`. Stdout is
        # pointed elsewhere so that the flush at interpreter exit does not fail as well.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return _EXIT_FAILURE
    except (DocsearchError, sqlite3.Error, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _EXIT_FAILURE
    except KeyboardInterrupt:
        return _EXIT_INTERRUPTED
    return exit_code


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, help="directory of the index and model cache")
    common.add_argument("--model", help="embedding model name")

    parser = argparse.ArgumentParser(
        prog="docsearch", description="Search your own PDF documents, locally."
    )
    parser.add_argument("--version", action="version", version=f"docsearch {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", parents=[common], help="index a file or directory")
    ingest.add_argument(
        "path", type=_non_empty_path, help="PDF file, or directory to search recursively"
    )
    ingest.add_argument(
        "--prune",
        action="store_true",
        help="remove documents under this path whose files no longer exist",
    )
    ingest.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "delete the whole index first, including documents outside this path; "
            "needed after changing the model or chunk settings"
        ),
    )
    ingest.add_argument("--chunk-size", type=int, help="target chunk size in characters")
    ingest.add_argument("--chunk-overlap", type=int, help="chunk overlap in characters")
    ingest.set_defaults(run=_run_ingest)

    commands.add_parser(
        "serve", parents=[common], help="run the MCP server over stdio"
    ).set_defaults(run=_run_serve)

    search = commands.add_parser("search", parents=[common], help="search from the command line")
    search.add_argument("query", help="what to search for")
    search.add_argument(
        "-k", type=int, default=search_documents.DEFAULT_K, help="number of results to return"
    )
    search.add_argument("--document", help="only search documents matching this id or name")
    search.add_argument(
        "--strategy",
        choices=[strategy.value for strategy in Strategy],
        default=Strategy.HYBRID.value,
        help="retrieval strategy",
    )
    search.set_defaults(run=_run_search)

    commands.add_parser(
        "stats", parents=[common], help="show what the index contains"
    ).set_defaults(run=_run_stats)
    return parser


def _non_empty_path(value: str) -> Path:
    # Path("") means the working directory, so an unset shell variable would otherwise
    # rebuild or prune the index from whatever happens to be there.
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return Path(value)


def _run_ingest(arguments: argparse.Namespace, settings: Settings) -> int:
    # Imported here because pdfplumber is slow to import, and MCP clients start `serve`
    # through this module and wait for it to initialize.
    from docsearch.ingest.discovery import discover_files  # noqa: PLC0415
    from docsearch.ingest.parsers import supported_extensions  # noqa: PLC0415
    from docsearch.ingest.pipeline import IngestOptions, ingest  # noqa: PLC0415

    embedder = FastEmbedEmbedder(settings.model, settings.model_cache_dir, local_files_only=False)
    if arguments.rebuild:
        # Checked first, or a mistyped path or an unusable model would delete the index and
        # put nothing back. Embedding once forces the model to load and download.
        if not discover_files(arguments.path, supported_extensions()):
            raise IngestPathError(
                f"No documents found under {arguments.path}, so the index was not rebuilt."
            )
        embedder.embed_passages(["preflight"])
        delete_index(settings.db_path)
        _report(f"Deleted the existing index at {settings.db_path}")

    options = IngestOptions(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        prune=arguments.prune,
    )
    with closing(open_for_writing(settings.db_path)) as connection:
        summary = ingest(arguments.path, Repository(connection), embedder, options, _report)

    print(
        f"Documents added: {summary.added}, updated: {summary.updated}, "
        f"skipped: {summary.skipped}, removed: {summary.removed}. "
        f"Chunks created: {summary.chunks_created}."
    )
    for path in summary.scanned:
        print(f"No extractable text, OCR would be needed: {path}")
    for failure in summary.failed:
        print(f"Failed: {failure.path}: {failure.reason}")
    return _EXIT_FAILURE if summary.failed else _EXIT_OK


def _run_serve(_arguments: argparse.Namespace, settings: Settings) -> int:
    serve(settings)
    return _EXIT_OK


def _run_search(arguments: argparse.Namespace, settings: Settings) -> int:
    embedder = FastEmbedEmbedder(settings.model, settings.model_cache_dir, local_files_only=True)
    with closing(open_existing(settings.db_path)) as connection:
        context = ToolContext(repository=Repository(connection), embedder=embedder)
        tool_arguments = {
            "query": arguments.query,
            "k": arguments.k,
            "document": arguments.document,
            "strategy": arguments.strategy,
        }
        print(search_documents.TOOL.run(context, tool_arguments))
    return _EXIT_OK


def _run_stats(_arguments: argparse.Namespace, settings: Settings) -> int:
    with closing(open_existing(settings.db_path)) as connection:
        print(f"Index: {settings.db_path}")
        print(format_stats(Repository(connection).get_stats()))
    return _EXIT_OK


def _report(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
