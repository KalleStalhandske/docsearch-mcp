import itertools
from pathlib import Path

import pytest

from docsearch.ingest.chunking import chunk_document, is_slide_document, split_text
from docsearch.ingest.cleaning import clean_pages
from docsearch.ingest.parsers.base import ParsedPage
from docsearch.ingest.parsers.pdf import PdfParser
from tests.pdf_factory import prose_pages, slide_pages, write_pdf

SENTENCE = "Normal forms reduce redundancy in relational tables."


def page(number: int, text: str) -> ParsedPage:
    return ParsedPage(page_number=number, text=text)


def prose(paragraphs: int = 4, sentences: int = 8) -> str:
    return "\n\n".join(
        " ".join(f"Paragraph {p} sentence {s} is about databases." for s in range(sentences))
        for p in range(paragraphs)
    )


def test_short_text_is_one_chunk() -> None:
    assert split_text("Just a few words.", 100, 10) == ["Just a few words."]


def test_empty_text_has_no_chunks() -> None:
    assert split_text("", 100, 10) == []
    assert split_text("  \n\n  ", 100, 10) == []


def test_paragraphs_are_packed_up_to_the_target_size() -> None:
    text = "first paragraph\n\nsecond paragraph\n\nthird paragraph"

    assert split_text(text, 40, 0) == ["first paragraph\n\nsecond paragraph", "third paragraph"]


def test_splits_prefer_paragraph_boundaries() -> None:
    first = "a" * 30
    second = "b" * 30

    assert split_text(f"{first}\n\n{second}", 40, 0) == [first, second]


def test_long_paragraph_is_split_at_sentence_ends() -> None:
    text = " ".join([SENTENCE] * 5)

    chunks = split_text(text, 120, 0)

    assert len(chunks) > 1
    assert all(chunk.endswith(".") for chunk in chunks)


def test_very_long_sentence_is_split_at_whitespace() -> None:
    words = [f"word{i}" for i in range(200)]

    chunks = split_text(" ".join(words), 100, 0)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert " ".join(chunks).split() == words


def test_text_without_whitespace_is_cut_hard() -> None:
    chunks = split_text("x" * 250, 100, 0)

    assert [len(chunk) for chunk in chunks] == [100, 100, 50]


def test_lines_without_spaces_are_split_at_line_breaks() -> None:
    lines = ["x" * 40 for _ in range(5)]

    chunks = split_text("\n".join(lines), 100, 0)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "\n".join(chunks).split() == lines


def test_overlap_is_dropped_when_it_has_no_word_boundary() -> None:
    chunks = split_text(f"{'x' * 50}\n\n{'y' * 40}", 60, 10)

    assert chunks == ["x" * 50, "y" * 40]


@pytest.mark.parametrize(
    ("size", "overlap"), [(200, 0), (200, 30), (500, 150), (60, 59), (80, 20), (1000, 150)]
)
def test_chunks_respect_size_and_keep_every_word_in_order(size: int, overlap: int) -> None:
    tokens = [f"p{p}s{s}" for p in range(6) for s in range(60)]
    paragraphs = [" ".join(tokens[start : start + 60]) for start in range(0, len(tokens), 60)]

    chunks = split_text("\n\n".join(paragraphs), size, overlap)

    assert all(0 < len(chunk) <= size for chunk in chunks)
    seen: list[str] = []
    for token in (word for chunk in chunks for word in chunk.split()):
        if token not in seen:
            seen.append(token)
    assert seen == tokens


def test_long_unpunctuated_text_overlaps_real_content() -> None:
    tokens = [f"t{i:04d}" for i in range(1000)]

    chunks = split_text(" ".join(tokens), 1000, 150)

    for previous, current in itertools.pairwise(chunks):
        shared = set(previous.split()) & set(current.split())
        assert len(" ".join(sorted(shared))) >= 140


def test_cuts_prefer_a_nearby_line_break_over_a_space() -> None:
    rows = [f"row {i} with several words" for i in range(20)]

    chunks = split_text("\n".join(rows), 100, 0)

    assert all(chunk.split("\n")[-1] in rows for chunk in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (10, -1), (10, 10)])
def test_invalid_sizes_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        split_text("some text", size, overlap)


def test_overlap_repeats_the_end_of_the_previous_chunk() -> None:
    chunks = split_text(prose(), 200, 50)

    assert len(chunks) > 1
    for previous, current in itertools.pairwise(chunks):
        first_words = " ".join(current.split()[:2])
        assert first_words in previous[-60:]


def test_overlap_starts_at_a_word_boundary() -> None:
    text = prose()
    words = set(text.split())

    for chunk in split_text(text, 200, 50):
        assert chunk.split()[0] in words


def test_overlap_never_pushes_a_chunk_over_the_size() -> None:
    unit = "y" * 95

    chunks = split_text(f"{'z' * 50} tail\n\n{unit}", 100, 50)

    assert all(len(chunk) <= 100 for chunk in chunks)
    assert chunks[-1].endswith(unit)


def test_empty_pages_are_skipped_and_numbering_is_kept() -> None:
    long_page = "word " * 200
    pages = [page(1, long_page), page(2, ""), page(3, "   \n"), page(4, long_page)]

    chunks = chunk_document(pages, 300, 30)

    assert {chunk.page_number for chunk in chunks} == {1, 4}
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_document_without_text_has_no_chunks() -> None:
    assert chunk_document([page(1, ""), page(2, " ")], 100, 10) == []
    assert chunk_document([], 100, 10) == []


def test_chunks_do_not_cross_page_boundaries() -> None:
    pages = [page(1, "alpha " * 200), page(2, "beta " * 200)]

    chunks = chunk_document(pages, 300, 50)

    for chunk in chunks:
        expected = "alpha" if chunk.page_number == 1 else "beta"
        assert set(chunk.text.split()) == {expected}


def test_slide_detection_uses_the_median_page_length() -> None:
    short = [page(i, "A short slide") for i in range(1, 6)]
    long = [page(i, "x" * 2000) for i in range(1, 6)]

    assert is_slide_document(short)
    assert not is_slide_document(long)
    assert is_slide_document([*short, page(6, "x" * 2000)])


@pytest.mark.parametrize(("length", "expected"), [(500, True), (501, False)])
def test_slide_detection_boundary(length: int, expected: bool) -> None:
    pages = [page(i, "x" * length) for i in range(1, 4)]

    assert is_slide_document(pages) is expected


def test_empty_pages_do_not_affect_slide_detection() -> None:
    pages = [page(1, "x" * 2000), page(2, ""), page(3, ""), page(4, "x" * 2000)]

    assert not is_slide_document(pages)
    assert not is_slide_document([])


def test_slides_become_one_chunk_per_page_even_when_above_the_target_size() -> None:
    text = "First point.\n\nSecond point.\n\nThird point."
    pages = [page(i, text) for i in range(1, 4)]

    chunks = chunk_document(pages, 30, 5)

    assert [(chunk.page_number, chunk.text) for chunk in chunks] == [(i, text) for i in (1, 2, 3)]


@pytest.mark.parametrize(("length", "chunk_count"), [(100, 1), (101, 2)])
def test_slide_page_stays_whole_up_to_twice_the_target(length: int, chunk_count: int) -> None:
    text = ("word " * 30)[: length - 1] + "x"
    pages = [page(1, "Short"), page(2, "Short"), page(3, text)]

    chunks = [chunk for chunk in chunk_document(pages, 50, 0) if chunk.page_number == 3]

    assert (len(chunks) == 1) == (chunk_count == 1)


def test_slide_page_is_split_beyond_what_the_model_can_embed() -> None:
    text = "word " * 500
    pages = [page(1, "Short"), page(2, "Short"), page(3, text)]

    chunks = [chunk for chunk in chunk_document(pages, 2000, 0) if chunk.page_number == 3]

    assert len(chunks) > 1


def test_unusually_long_slide_is_still_split() -> None:
    pages = [page(1, "Short"), page(2, "Short"), page(3, "Short"), page(4, "word " * 100)]

    chunks = chunk_document(pages, 100, 10)

    assert sum(chunk.page_number == 4 for chunk in chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)


def test_generated_prose_pdf_keeps_page_numbers(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "prose.pdf", prose_pages(3))
    pages = clean_pages(PdfParser().parse(path).pages)

    chunks = chunk_document(pages, 100, 20)

    assert not is_slide_document(pages)
    assert {chunk.page_number for chunk in chunks} == {1, 2, 3}
    assert any("second paragraph on page 2" in c.text and c.page_number == 2 for c in chunks)


def test_generated_slide_pdf_has_one_chunk_per_page(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "slides.pdf", slide_pages(6))
    pages = clean_pages(PdfParser().parse(path).pages)

    chunks = chunk_document(pages, 20, 5)

    assert is_slide_document(pages)
    assert [chunk.page_number for chunk in chunks] == list(range(1, 7))
