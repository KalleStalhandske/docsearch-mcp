from importlib.metadata import version

import docsearch


def test_version_matches_package_metadata() -> None:
    assert docsearch.__version__ == version("docsearch-mcp")
