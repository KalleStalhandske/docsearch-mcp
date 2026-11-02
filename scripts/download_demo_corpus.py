"""Download a small set of openly licensed PDFs to try docsearch with."""

import argparse
import http.client
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "demo_corpus"
_USER_AGENT = "docsearch-mcp demo corpus downloader"
_TIMEOUT_SECONDS = 120
_PDF_MAGIC = b"%PDF-"

Opener = Callable[[str], BinaryIO]


@dataclass(frozen=True)
class DemoDocument:
    """A document, where to get it, and what its license requires us to credit."""

    file_name: str
    url: str
    credit: str
    license: str


DOCUMENTS = (
    DemoDocument(
        file_name="colbertv2.pdf",
        url="https://arxiv.org/pdf/2112.01488v3",
        credit="Santhanam et al., ColBERTv2: Effective and Efficient Retrieval via "
        "Lightweight Late Interaction",
        license="CC BY 4.0",
    ),
    DemoDocument(
        file_name="loco-m2-bert.pdf",
        url="https://arxiv.org/pdf/2402.07440v3",
        credit="Saad-Falcon et al., Benchmarking and Building Long-Context Retrieval Models "
        "with LoCo and M2-BERT",
        license="CC BY 4.0",
    ),
    DemoDocument(
        file_name="vagledning-forskningsdata.pdf",
        url="https://zenodo.org/api/records/6352658/files/"
        "Va%CC%88gledning_forskningsdata_med_personuppgifter_2022-02-22.pdf/content",
        credit="Swedish National Data Service, Vägledning för utlämnande av forskningsdata "
        "med personuppgifter",
        license="CC BY 4.0",
    ),
    DemoDocument(
        file_name="dmp-webinarium-slides.pdf",
        url="https://zenodo.org/api/records/1494143/files/20181005DMPforISDwebinar1slides.pdf/content",
        credit="Philipson, DMPs for PhD-students using DMPonline: slides from two webinars",
        license="CC BY 4.0",
    ),
)


class DownloadError(Exception):
    """A document could not be downloaded."""


def open_url(url: str) -> BinaryIO:
    """Open a URL for reading, identifying this script to the server."""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    return cast("BinaryIO", urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS))


def download(document: DemoDocument, output: Path, opener: Opener = open_url) -> bool:
    """Download one document, returning False if it is already present."""
    target = output / document.file_name
    if target.exists():
        return False
    try:
        with opener(document.url) as response:
            content = response.read()
    # OSError covers URLError and timeouts. HTTPException covers a body cut off midway,
    # which urllib does not wrap because the request itself succeeded.
    except (OSError, http.client.HTTPException) as exc:
        raise DownloadError(f"Could not download {document.url}: {exc}") from exc
    if not content.startswith(_PDF_MAGIC):
        raise DownloadError(f"{document.url} did not return a PDF")
    # Written to the side first, so that an interrupted write is never taken for a finished
    # document on the next run.
    partial = target.with_name(f"{target.name}.part")
    partial.write_bytes(content)
    partial.replace(target)
    return True


def main(argv: list[str] | None = None) -> int:
    """Download every demo document that is missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="target directory")
    arguments = parser.parse_args(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)

    failed = 0
    for document in DOCUMENTS:
        try:
            downloaded = download(document, arguments.output)
        except DownloadError as exc:
            print(f"error: {exc}", file=sys.stderr)
            failed += 1
            continue
        state = "downloaded" if downloaded else "already present"
        print(f"{document.file_name}: {state} ({document.license}: {document.credit})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
