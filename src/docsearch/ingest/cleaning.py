"""Pure functions that remove common PDF noise from extracted text."""

import itertools
import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence

from docsearch.ingest.parsers.base import ParsedPage

_EDGE_LINES = 2
_MIN_REPEATS = 3
_MIN_REPEAT_RATIO = 0.7
# Books alternate running headers between odd and even pages, so a line confined to one
# page parity only has to appear on a little under half of the pages.
_MIN_SINGLE_PARITY_RATIO = 0.4
_SINGLE_PARITY_SHARE = 0.9
# Three or four occurrences often share a parity by chance, as a slide title can.
_MIN_SINGLE_PARITY_REPEATS = 5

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

_SOFT_HYPHEN = "\u00ad"
_HYPHENS = "-\u2010\u2011"
_LETTERS = r"[^\W\d_]+"
_LINE_END_SOFT_HYPHEN = re.compile(rf"{_SOFT_HYPHEN}\n(?=[^\W\d_])")
_LINE_END_HYPHEN = re.compile(rf"({_LETTERS})[{_HYPHENS}]\n(?=({_LETTERS}))")
_WORD = re.compile(rf"{_LETTERS}(?:[{_HYPHENS}]{_LETTERS})*")
_NUMBER = re.compile(r"\d{1,9}")
_INLINE_WHITESPACE = re.compile(r"[^\S\n]+")
_BLANK_LINES = re.compile(r"\n{3,}")

# In "hälso- och sjukvård" or "first- and second-order" the hyphen stands in for a
# shared word part, so a following conjunction means the words must not be joined.
_CONJUNCTIONS = frozenset({"och", "eller", "respektive", "and", "or", "to"})


def clean_pages(pages: Sequence[ParsedPage]) -> list[ParsedPage]:
    """Clean every page; pages without remaining text are kept with empty text."""
    normalized = [normalize_unicode(page.text) for page in pages]
    texts = [normalize_whitespace(text) for text in remove_repeated_edges(normalized)]
    vocabulary = build_vocabulary(texts)
    return [
        ParsedPage(page_number=page.page_number, text=join_hyphenated_words(text, vocabulary))
        for page, text in zip(pages, texts, strict=True)
    ]


def normalize_unicode(text: str) -> str:
    """Compose characters and expand typographic ligatures."""
    return unicodedata.normalize("NFC", text).translate(_LIGATURES)


def remove_repeated_edges(pages: Sequence[str]) -> list[str]:
    """Remove running headers, footers and page numbers.

    A line counts as repeated if it recurs at the same edge of many pages, or if it
    differs only by a number that rises in step with the page, as a page number does.
    A heading numbered exactly like the pages, such as one "Uppgift N" per page, cannot
    be told apart from that and is removed too. The first copy of a repeated line with
    letters in it is kept, so that a course name found only in the header stays searchable.
    """
    page_count = sum(1 for page in pages if page.strip())
    repeated_tops = _repeated_keys(pages, page_count, top=True)
    repeated_bottoms = _repeated_keys(pages, page_count, top=False)
    kept_once: set[str] = set()
    cleaned: list[str] = []
    for index, page in enumerate(pages):
        cleaned.append(_strip_edges(page, index, repeated_tops, repeated_bottoms, kept_once))
    return cleaned


def build_vocabulary(pages: Iterable[str]) -> frozenset[str]:
    """Collect the casefolded words of a document, with hyphens normalized.

    Compounds are also stored as adjacent pairs, because a line break in
    "state-of-the-art" only shows its two neighbouring parts.
    """
    vocabulary: set[str] = set()
    for page in pages:
        for match in _WORD.finditer(page):
            word = _hyphen_key(match.group(0))
            vocabulary.add(word)
            parts = word.split("-")
            vocabulary.update(f"{a}-{b}" for a, b in itertools.pairwise(parts))
    return frozenset(vocabulary)


def join_hyphenated_words(text: str, vocabulary: Collection[str] = frozenset()) -> str:
    """Rejoin words split across a line break by hyphenation.

    A hyphen at a line end is ambiguous, so this is a best effort. The hyphen stays if
    the next word starts uppercase, if the first part is a single letter or ends
    uppercase, or if the document uses the hyphenated form elsewhere and never the joined
    one. Unless the joined form is known, it also stays before a conjunction. Lowercase
    compounds without such evidence are joined.
    """

    def join(match: re.Match[str]) -> str:
        head, tail = match.group(1), match.group(2)
        return head if _is_hyphenation(head, tail, vocabulary) else match.group(0)

    without_soft_breaks = _LINE_END_SOFT_HYPHEN.sub("", text)
    return _LINE_END_HYPHEN.sub(join, without_soft_breaks).replace(_SOFT_HYPHEN, "")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces and blank lines and trim every line."""
    lines = [_INLINE_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _is_hyphenation(head: str, tail: str, vocabulary: Collection[str]) -> bool:
    if len(head) < 2 or not head[-1].islower() or not tail[0].islower():
        return False
    if f"{head}{tail}".casefold() in vocabulary:
        return True
    if tail.casefold() in _CONJUNCTIONS:
        return False
    return f"{head}-{tail}".casefold() not in vocabulary


def _hyphen_key(word: str) -> str:
    return re.sub(f"[{_HYPHENS}]", "-", word).casefold()


def _repeated_keys(pages: Sequence[str], page_count: int, *, top: bool) -> set[str]:
    occurrences: defaultdict[str, set[int]] = defaultdict(set)
    for index, page in enumerate(pages):
        content = [line for line in page.split("\n") if line.strip()]
        lines = content[:_EDGE_LINES] if top else content[-_EDGE_LINES:][::-1]
        for position, line in enumerate(lines):
            for key in _edge_keys(line, index, outermost=position == 0):
                occurrences[key].add(index)
    return {key for key, indexes in occurrences.items() if _is_repeated(indexes, page_count)}


def _is_repeated(indexes: Collection[int], page_count: int) -> bool:
    count = len(indexes)
    if count < _MIN_REPEATS:
        return False
    if count >= _MIN_REPEAT_RATIO * page_count:
        return True
    if count < _MIN_SINGLE_PARITY_REPEATS:
        return False
    odd = sum(index % 2 for index in indexes)
    single_parity = max(odd, count - odd) >= _SINGLE_PARITY_SHARE * count
    return single_parity and count >= _MIN_SINGLE_PARITY_RATIO * page_count


def _edge_keys(line: str, page_index: int, *, outermost: bool) -> set[str]:
    words = _line_key(line)
    keys = {words}
    # Only the outermost line, or a bare number, can be a page number. Accepting any
    # second line would treat a slide's numbered title and subtitle as noise when both
    # track the page.
    if outermost or words.isdigit():
        for match in _NUMBER.finditer(words):
            masked = f"{words[: match.start()]}#{words[match.end() :]}"
            keys.add(f"{masked}\0{int(match.group()) - page_index}")
    return keys


def _strip_edges(
    page: str,
    page_index: int,
    repeated_tops: set[str],
    repeated_bottoms: set[str],
    kept_once: set[str],
) -> str:
    lines = page.split("\n")
    content = [index for index, line in enumerate(lines) if line.strip()]
    removed = _edge_run(lines, content[:_EDGE_LINES], page_index, repeated_tops, kept_once)
    removed |= _edge_run(
        lines, content[-_EDGE_LINES:][::-1], page_index, repeated_bottoms, kept_once
    )
    # Sparse slides can consist only of lines that look repeated. Losing a whole page
    # is worse than keeping a header.
    if removed.issuperset(content):
        return page
    return "\n".join(line for index, line in enumerate(lines) if index not in removed)


def _edge_run(
    lines: Sequence[str],
    indexes: Sequence[int],
    page_index: int,
    repeated: set[str],
    kept_once: set[str],
) -> set[int]:
    """Return line indexes to remove, walking inwards from the page edge."""
    run: set[int] = set()
    for position, index in enumerate(indexes):
        keys = _edge_keys(lines[index], page_index, outermost=position == 0)
        matches = keys & repeated
        if not matches:
            break
        label = min(match.partition("\0")[0] for match in matches)
        if label not in kept_once and any(character.isalpha() for character in label):
            kept_once.add(label)
            continue
        run.add(index)
    return run


def _line_key(line: str) -> str:
    return " ".join(line.casefold().split())
