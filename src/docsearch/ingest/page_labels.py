"""Detection of the page numbers printed on the pages themselves."""

import bisect
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import NamedTuple

# A printed number is trusted only when nearby pages carry numbers that rise in step with
# it. Neighbours rather than the whole document are compared, because the offset between
# printed and PDF page numbers changes wherever a book inserts unnumbered plates or
# restarts its numbering.
_NEIGHBOURHOOD = 10
_MIN_AGREEING_NEIGHBOURS = 2

_LABEL = re.compile(r"(?P<prefix>\D*(?:\d+\D+)*?)(?P<number>\d{1,5})")
_ROMAN = re.compile(r"m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
_ROMAN_VALUES = {"m": 1000, "d": 500, "c": 100, "l": 50, "x": 10, "v": 5, "i": 1}
_ROMAN_PREFIX = "\0roman"
_TOKEN_PUNCTUATION = "()[]|-\u2013\u2014"
# In footers such as "Page 3 of 10" the number is the second word, not the first or last.
_PAGE_WORDS = frozenset({"page", "p.", "sida", "s."})


class _Candidate(NamedTuple):
    label: str
    # Pages printed with consecutive numbers share a key: the non-numeric part of the label
    # and the difference between the printed number and the page index.
    key: tuple[str, int]


def detect_page_labels(pages: Sequence[str]) -> list[str | None]:
    """Return the page number printed on each page, or None where none could be found.

    Only the first and last word of the outermost line at the top and at the bottom of a
    page are considered, as running headers and footers put the page number there, plus the
    word after "Page" or "Sida". Labels such as ``321``, ``xiii`` and ``542.e37`` are
    recognized. Text that the parser places after the footer, such as sideways margin text,
    hides the footer's number.
    """
    candidates = [_candidates(text, index) for index, text in enumerate(pages)]
    pages_by_key: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
    for index, page_candidates in enumerate(candidates):
        for candidate in page_candidates:
            pages_by_key[candidate.key].append(index)
    return [
        _best_label(index, page_candidates, pages_by_key)
        for index, page_candidates in enumerate(candidates)
    ]


def _best_label(
    index: int,
    candidates: Sequence[_Candidate],
    pages_by_key: dict[tuple[str, int], list[int]],
) -> str | None:
    best: str | None = None
    best_support = _MIN_AGREEING_NEIGHBOURS - 1
    for candidate in candidates:
        # The page lists are built in page order, so they are already sorted.
        pages = pages_by_key[candidate.key]
        nearby = bisect.bisect_right(pages, index + _NEIGHBOURHOOD) - bisect.bisect_left(
            pages, index - _NEIGHBOURHOOD
        )
        support = nearby - 1
        if support > best_support:
            best, best_support = candidate.label, support
    return best


def _candidates(text: str, index: int) -> list[_Candidate]:
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return []
    candidates: dict[tuple[str, int], _Candidate] = {}
    for line in dict.fromkeys((lines[0], lines[-1])):
        for word in _edge_words(line):
            candidate = _candidate(word, index)
            if candidate is not None:
                candidates.setdefault(candidate.key, candidate)
    return list(candidates.values())


def _edge_words(line: str) -> list[str]:
    words = [stripped for word in line.split() if (stripped := word.strip(_TOKEN_PUNCTUATION))]
    if not words:
        return []
    edge = [words[0], words[-1]]
    if len(words) > 1 and words[0].casefold() in _PAGE_WORDS:
        edge.append(words[1])
    return list(dict.fromkeys(edge))


def _candidate(token: str, index: int) -> _Candidate | None:
    folded = token.casefold()
    if _ROMAN.fullmatch(folded):
        return _Candidate(token, (_ROMAN_PREFIX, _roman_value(folded) - index))
    match = _LABEL.fullmatch(token)
    if match is None:
        return None
    return _Candidate(token, (match.group("prefix"), int(match.group("number")) - index))


def _roman_value(numeral: str) -> int:
    values = [_ROMAN_VALUES[letter] for letter in numeral]
    return sum(
        -value if value < following else value
        for value, following in zip(values, [*values[1:], 0], strict=True)
    )
