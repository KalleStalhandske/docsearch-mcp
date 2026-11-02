from pathlib import Path

from docsearch.errors import DocsearchError, IndexNotFoundError, ModelMismatchError


def test_index_not_found_names_path_and_ingest_command() -> None:
    error = IndexNotFoundError(Path("/data/docsearch.db"))

    assert isinstance(error, DocsearchError)
    assert "/data/docsearch.db" in str(error)
    assert "docsearch ingest" in str(error)


def test_model_mismatch_names_both_models_and_rebuild_flag() -> None:
    error = ModelMismatchError("old/model", 384, "new/model")

    assert isinstance(error, DocsearchError)
    message = str(error)
    assert "old/model" in message
    assert "384" in message
    assert "new/model" in message
    assert "--rebuild" in message
