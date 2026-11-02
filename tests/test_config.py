from pathlib import Path

import pytest

from docsearch.config import DEFAULT_MODEL, load_settings
from docsearch.errors import ConfigurationError


def test_defaults_use_home_data_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    settings = load_settings(env={})

    assert settings.data_dir == tmp_path / ".local" / "share" / "docsearch"
    assert settings.model == DEFAULT_MODEL


def test_xdg_data_home_is_respected(tmp_path: Path) -> None:
    settings = load_settings(env={"XDG_DATA_HOME": str(tmp_path)})

    assert settings.data_dir == tmp_path / "docsearch"


def test_environment_variables_are_applied(tmp_path: Path) -> None:
    settings = load_settings(
        env={
            "DOCSEARCH_DATA_DIR": str(tmp_path),
            "DOCSEARCH_MODEL": "some/model",
            "DOCSEARCH_CHUNK_SIZE": "500",
            "DOCSEARCH_CHUNK_OVERLAP": "50",
        }
    )

    assert settings.db_path == tmp_path / "docsearch.db"
    assert settings.model_cache_dir == tmp_path / "models"
    assert settings.model == "some/model"
    assert (settings.chunk_size, settings.chunk_overlap) == (500, 50)


def test_overrides_win_over_environment_and_none_is_ignored() -> None:
    settings = load_settings(
        env={"DOCSEARCH_CHUNK_SIZE": "500", "DOCSEARCH_MODEL": "env/model"},
        chunk_size=800,
        model=None,
    )

    assert settings.chunk_size == 800
    assert settings.model == "env/model"


@pytest.mark.parametrize(
    "env",
    [
        {"DOCSEARCH_CHUNK_SIZE": "not-a-number"},
        {"DOCSEARCH_CHUNK_SIZE": "0"},
        {"DOCSEARCH_CHUNK_OVERLAP": "-1"},
        {"DOCSEARCH_CHUNK_SIZE": "100", "DOCSEARCH_CHUNK_OVERLAP": "100"},
        {"DOCSEARCH_MODEL": ""},
        {"DOCSEARCH_DATA_DIR": ""},
        {"DOCSEARCH_DATA_DIR": "relative/path"},
    ],
)
def test_invalid_values_raise_configuration_error(env: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError, match="Invalid configuration"):
        load_settings(env=env)


def test_tilde_in_data_dir_is_expanded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    settings = load_settings(env={"DOCSEARCH_DATA_DIR": "~/index"})

    assert settings.data_dir == tmp_path / "index"


def test_data_dir_variable_wins_over_xdg(tmp_path: Path) -> None:
    env = {"DOCSEARCH_DATA_DIR": str(tmp_path / "explicit"), "XDG_DATA_HOME": str(tmp_path)}

    assert load_settings(env=env).data_dir == tmp_path / "explicit"


@pytest.mark.parametrize("xdg", ["", "relative/path"])
def test_unusable_xdg_data_home_falls_back_to_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, xdg: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    settings = load_settings(env={"XDG_DATA_HOME": xdg})

    assert settings.data_dir == tmp_path / ".local" / "share" / "docsearch"


def test_data_dir_override_wins_over_environment(tmp_path: Path) -> None:
    env = {"DOCSEARCH_DATA_DIR": str(tmp_path / "env")}

    assert load_settings(env=env, data_dir=tmp_path / "flag").data_dir == tmp_path / "flag"


def test_invalid_override_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="DOCSEARCH_CHUNK_SIZE"):
        load_settings(env={}, data_dir=tmp_path, chunk_size=0)


def test_cross_field_error_has_no_pydantic_prefix(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as excinfo:
        load_settings(env={}, data_dir=tmp_path, chunk_size=10, chunk_overlap=10)

    assert "Value error" not in str(excinfo.value)


def test_unknown_home_directory_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_home() -> Path:
        raise RuntimeError("no home")

    monkeypatch.setattr(Path, "home", no_home)

    with pytest.raises(ConfigurationError, match="DOCSEARCH_DATA_DIR"):
        load_settings(env={})
