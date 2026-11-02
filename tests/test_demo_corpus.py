import http.client
import io
from pathlib import Path
from typing import BinaryIO
from urllib.error import URLError

import pytest
from scripts import download_demo_corpus as demo
from scripts.download_demo_corpus import DOCUMENTS, DemoDocument, DownloadError, download

DOCUMENT = DemoDocument(file_name="doc.pdf", url="https://example.org/doc", credit="A", license="B")


def serving(content: bytes) -> demo.Opener:
    def opener(_url: str) -> BinaryIO:
        return io.BytesIO(content)

    return opener


def test_every_document_is_credited_and_openly_licensed() -> None:
    assert len({document.file_name for document in DOCUMENTS}) == len(DOCUMENTS)
    for document in DOCUMENTS:
        assert document.file_name.endswith(".pdf")
        assert document.url.startswith("https://")
        assert document.credit
        assert document.license == "CC BY 4.0"


def test_download_writes_the_pdf(tmp_path: Path) -> None:
    assert download(DOCUMENT, tmp_path, serving(b"%PDF-1.7 content")) is True

    assert (tmp_path / "doc.pdf").read_bytes() == b"%PDF-1.7 content"
    assert [path.name for path in tmp_path.iterdir()] == ["doc.pdf"]


def test_existing_files_are_not_downloaded_again(tmp_path: Path) -> None:
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-old")

    def fail(_url: str) -> BinaryIO:
        raise AssertionError("must not download")

    assert download(DOCUMENT, tmp_path, fail) is False
    assert (tmp_path / "doc.pdf").read_bytes() == b"%PDF-old"


def test_a_response_that_is_not_a_pdf_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="did not return a PDF"):
        download(DOCUMENT, tmp_path, serving(b"<html>Rate limited</html>"))

    assert list(tmp_path.iterdir()) == []


def test_network_failures_are_reported(tmp_path: Path) -> None:
    def fail(_url: str) -> BinaryIO:
        raise URLError("no route")

    with pytest.raises(DownloadError, match="no route"):
        download(DOCUMENT, tmp_path, fail)


@pytest.mark.parametrize(
    "error", [http.client.IncompleteRead(b""), ConnectionResetError("reset"), TimeoutError("slow")]
)
def test_failures_while_reading_the_body_are_reported(tmp_path: Path, error: Exception) -> None:
    class Broken(io.BytesIO):
        def read(self, _size: int | None = -1) -> bytes:
            raise error

    def opener(_url: str) -> BinaryIO:
        return Broken()

    with pytest.raises(DownloadError):
        download(DOCUMENT, tmp_path, opener)

    assert list(tmp_path.iterdir()) == []


def test_main_reports_failures_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_download(document: DemoDocument, _output: Path) -> bool:
        if document is DOCUMENTS[0]:
            raise DownloadError("first failed")
        return True

    monkeypatch.setattr(demo, "download", fake_download)

    assert demo.main(["--output", str(tmp_path / "new")]) == 1

    captured = capsys.readouterr()
    assert "first failed" in captured.err
    assert DOCUMENTS[-1].file_name in captured.out
    assert (tmp_path / "new").is_dir()


def test_main_succeeds_when_everything_is_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for document in DOCUMENTS:
        (tmp_path / document.file_name).write_bytes(b"%PDF-")

    assert demo.main(["--output", str(tmp_path)]) == 0

    assert "already present" in capsys.readouterr().out
