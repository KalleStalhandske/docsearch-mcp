import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

import docsearch.cli
from docsearch.cli import main
from docsearch.errors import ModelUnavailableError
from docsearch.store.database import open_for_writing
from tests.fakes import FAKE_MODEL, FakeEmbedder
from tests.pdf_factory import prose_pages, slide_pages, write_pdf


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Replace the real embedder, recording the local_files_only flag of each use."""
    flags: list[bool] = []

    def create(model_name: str, _cache_dir: Path, *, local_files_only: bool) -> FakeEmbedder:
        flags.append(local_files_only)
        return FakeEmbedder(model_name=model_name)

    monkeypatch.setattr(docsearch.cli, "FastEmbedEmbedder", create)
    return flags


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    directory = tmp_path / "docs"
    directory.mkdir()
    write_pdf(directory / "prose.pdf", prose_pages(3))
    write_pdf(directory / "slides.pdf", slide_pages(6))
    return directory


def common(data_dir: Path) -> list[str]:
    return ["--data-dir", str(data_dir), "--model", FAKE_MODEL]


def run_ingest(docs: Path, data_dir: Path, *extra: str) -> int:
    return main(["ingest", str(docs), *common(data_dir), *extra])


def test_ingest_prints_a_summary_and_reports_progress_on_stderr(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_ingest(docs, data_dir) == 0

    captured = capsys.readouterr()
    assert "Documents added: 2, updated: 0, skipped: 0, removed: 0." in captured.out
    assert "Chunks created:" in captured.out
    assert "[1/2] prose.pdf: added" in captured.err
    assert "[1/2]" not in captured.out


def test_second_ingest_skips_everything(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    assert run_ingest(docs, data_dir) == 0

    assert "added: 0, updated: 0, skipped: 2" in capsys.readouterr().out


def test_ingest_may_download_the_model_but_search_may_not(
    docs: Path, data_dir: Path, fake_embedder: list[bool]
) -> None:
    run_ingest(docs, data_dir)
    main(["search", "transactions", *common(data_dir)])

    assert fake_embedder == [False, True]


def test_prune_flag_removes_deleted_files(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    (docs / "slides.pdf").unlink()
    capsys.readouterr()

    assert run_ingest(docs, data_dir, "--prune") == 0

    assert "removed: 1" in capsys.readouterr().out


def test_scanned_documents_are_reported(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scan = write_pdf(tmp_path / "scan.pdf", [[]])

    assert run_ingest(scan, data_dir) == 0

    assert f"OCR would be needed: {scan}" in capsys.readouterr().out


def test_failed_documents_are_reported_with_a_failing_exit_code(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")

    assert run_ingest(bad, data_dir) == 1

    assert f"Failed: {bad}" in capsys.readouterr().out


def test_changing_the_model_is_refused_until_rebuild(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    other = ["ingest", str(docs), "--data-dir", str(data_dir), "--model", "other/model"]
    capsys.readouterr()

    assert main(other) == 1
    assert "--rebuild" in capsys.readouterr().err

    assert main([*other, "--rebuild"]) == 0
    assert "Documents added: 2" in capsys.readouterr().out


def test_changing_the_chunk_size_is_refused_until_rebuild(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    other = ["ingest", str(docs), "--data-dir", str(data_dir), "--chunk-size", "500"]
    capsys.readouterr()

    assert main(other) == 1
    assert "--rebuild" in capsys.readouterr().err

    assert main([*other, "--rebuild"]) == 0
    assert "Documents added: 2" in capsys.readouterr().out


def test_search_after_changing_the_model_is_refused(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    code = main(["search", "q", "--data-dir", str(data_dir), "--model", "other/model"])

    assert code == 1
    assert "--rebuild" in capsys.readouterr().err


def test_rebuild_with_a_mistyped_path_keeps_the_index(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    assert run_ingest(docs / "typo", data_dir, "--rebuild") == 1
    assert "does not exist" in capsys.readouterr().err

    assert main(["stats", *common(data_dir)]) == 0
    assert "Documents: 2" in capsys.readouterr().out


def test_rebuild_with_an_empty_directory_keeps_the_index(
    docs: Path, tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    empty = tmp_path / "empty"
    empty.mkdir()
    capsys.readouterr()

    assert run_ingest(empty, data_dir, "--rebuild") == 1
    assert "not rebuilt" in capsys.readouterr().err

    assert main(["stats", *common(data_dir)]) == 0


def test_rebuild_with_an_unusable_model_keeps_the_index(
    docs: Path,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_ingest(docs, data_dir)

    class Unusable(FakeEmbedder):
        def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
            raise ModelUnavailableError("download failed")

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(
            docsearch.cli, "FastEmbedEmbedder", lambda *_args, **_kwargs: Unusable("other/model")
        )
        assert run_ingest(docs, data_dir, "--rebuild") == 1
    assert "download failed" in capsys.readouterr().err

    assert main(["stats", *common(data_dir)]) == 0
    assert "Documents: 2" in capsys.readouterr().out


def test_rebuild_removes_documents_outside_the_new_path(
    docs: Path, tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    other = tmp_path / "other"
    other.mkdir()
    write_pdf(other / "only.pdf", prose_pages(1))
    capsys.readouterr()

    assert run_ingest(other, data_dir, "--rebuild") == 0

    assert "Deleted the existing index" in capsys.readouterr().err
    assert main(["stats", *common(data_dir)]) == 0
    assert "Documents: 1" in capsys.readouterr().out


def test_rebuild_recovers_from_a_corrupt_index_as_the_error_advises(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir.mkdir()
    (data_dir / "docsearch.db").write_bytes(b"this is not a sqlite database, " * 100)

    assert run_ingest(docs, data_dir) == 1
    assert "--rebuild" in capsys.readouterr().err

    assert run_ingest(docs, data_dir, "--rebuild") == 0
    assert "Documents added: 2" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["", "   "])
def test_empty_ingest_path_is_refused(
    data_dir: Path, capsys: pytest.CaptureFixture[str], path: str
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["ingest", path, *common(data_dir), "--rebuild"])

    assert excinfo.value.code == 2
    assert "must not be empty" in capsys.readouterr().err


def test_database_errors_are_reported_without_a_traceback(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def locked(_settings: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(docsearch.cli, "serve", locked)

    assert main(["serve", *common(data_dir)]) == 1

    assert "error: database is locked" in capsys.readouterr().err


def test_file_system_errors_are_reported_without_a_traceback(
    docs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.touch()

    assert run_ingest(docs, blocker / "data") == 1

    assert capsys.readouterr().err.startswith("error: ")


def test_closed_output_pipe_exits_quietly(data_dir: Path) -> None:
    open_for_writing(data_dir / "docsearch.db").close()
    read_end, write_end = os.pipe()
    os.close(read_end)
    script = (
        "import sys;"
        "from docsearch.cli import main;"
        f"sys.exit(main(['stats', '--data-dir', {str(data_dir)!r}]))"
    )

    process = subprocess.run(
        [sys.executable, "-c", script],
        stdout=write_end,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
        check=False,
    )
    os.close(write_end)

    assert process.returncode == 1
    assert process.stderr == ""


def test_search_uses_the_same_formatting_as_the_tool(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    assert main(["search", "transactions", "-k", "2", *common(data_dir)]) == 0

    output = capsys.readouterr().out
    assert output.startswith("--- Result 1: ")
    assert output.count("--- Result") == 2


@pytest.mark.parametrize("strategy", ["keyword", "vector", "hybrid"])
def test_search_supports_every_strategy(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str], strategy: str
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    code = main(["search", "transactions", "--strategy", strategy, *common(data_dir)])

    assert code == 0
    assert "prose.pdf" in capsys.readouterr().out


def test_search_can_be_limited_to_a_document(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    main(["search", "stage", "--document", "slides", *common(data_dir)])

    output = capsys.readouterr().out
    assert "slides.pdf" in output
    assert "prose.pdf" not in output


def test_search_without_an_index_points_to_ingest(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["search", "q", *common(data_dir)]) == 1

    assert "docsearch ingest" in capsys.readouterr().err


def test_search_validates_input_like_the_tool(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    assert main(["search", "q", "-k", "500", *common(data_dir)]) == 1

    assert "k:" in capsys.readouterr().err


def test_stats_shows_totals_and_the_model(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, data_dir)
    capsys.readouterr()

    assert main(["stats", *common(data_dir)]) == 0

    output = capsys.readouterr().out
    assert "Documents: 2" in output
    assert "Pages: 9" in output
    assert FAKE_MODEL in output
    assert str(data_dir / "docsearch.db") in output


def test_stats_without_an_index_points_to_ingest(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["stats", *common(data_dir)]) == 1

    assert "docsearch ingest" in capsys.readouterr().err


def test_invalid_settings_are_reported_without_a_traceback(
    docs: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_ingest(docs, data_dir, "--chunk-size", "0") == 1

    assert "error: Invalid configuration" in capsys.readouterr().err


def test_chunk_flags_reach_the_pipeline(
    docs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_ingest(docs, tmp_path / "small", "--chunk-size", "100", "--chunk-overlap", "10")
    small = capsys.readouterr().out
    run_ingest(docs, tmp_path / "large", "--chunk-size", "1000", "--chunk-overlap", "10")
    large = capsys.readouterr().out

    def chunks(output: str) -> int:
        return int(output.split("Chunks created: ")[1].split(".", maxsplit=1)[0])

    assert chunks(small) > chunks(large)


def test_serve_runs_the_server_with_the_settings(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[Path] = []
    monkeypatch.setattr(docsearch.cli, "serve", lambda settings: served.append(settings.data_dir))

    assert main(["serve", *common(data_dir)]) == 0

    assert served == [data_dir]


def test_interrupt_exits_quietly(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(_settings: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(docsearch.cli, "serve", interrupted)

    assert main(["serve", *common(data_dir)]) == 130


def test_a_subcommand_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])

    assert excinfo.value.code == 2
    assert "command" in capsys.readouterr().err


def test_importing_the_cli_does_not_load_slow_dependencies() -> None:
    script = (
        "import sys, docsearch.cli;"
        "heavy = {'fastembed', 'onnxruntime', 'pdfplumber'} & set(sys.modules);"
        "sys.exit(f'loaded {heavy}' if heavy else 0)"
    )

    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
