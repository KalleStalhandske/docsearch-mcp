"""Text normalization shared by indexing and querying, which must agree on it."""

import unicodedata

# NFKC would expand ligatures too, but it also rewrites "n\u00b2" to "n2", which changes
# the meaning of formulas. So only the ligatures are expanded explicitly.
_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)


def normalize_unicode(text: str) -> str:
    """Compose characters and expand typographic ligatures."""
    return unicodedata.normalize("NFC", text).translate(_LIGATURES)
