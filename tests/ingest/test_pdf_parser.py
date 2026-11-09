from pathlib import Path

import pytest

from docsearch.errors import ParseError
from docsearch.ingest.parsers import parser_for, supported_extensions
from docsearch.ingest.parsers.pdf import PdfParser, join_lines, usable_title
from tests.pdf_factory import (
    prose_pages,
    slide_pages,
    write_letter_spaced_pdf,
    write_pdf,
    write_pdf_with_rotated_stamp,
    write_tightly_spaced_pdf,
    write_two_column_pdf,
)


def line(text: str, top: float, height: float = 10) -> dict[str, object]:
    return {"text": text, "top": top, "bottom": top + height}


def test_parser_registry_finds_pdf_parser_ignoring_case() -> None:
    assert isinstance(parser_for(Path("/d/FILE.PDF")), PdfParser)
    assert parser_for(Path("/d/file.txt")) is None
    assert ".pdf" in supported_extensions()


def test_pages_are_numbered_from_one_and_keep_their_text(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "prose.pdf", prose_pages(3))

    document = PdfParser().parse(path)

    assert [page.page_number for page in document.pages] == [1, 2, 3]
    assert "Section 6 opens" in document.pages[1].text
    assert "Section 6 opens" not in document.pages[0].text


def test_page_labels_stored_in_the_pdf_are_read(tmp_path: Path) -> None:
    labels = [(0, "ROMAN_LOWER", 1), (2, "ARABIC", 1)]
    path = write_pdf(tmp_path / "book.pdf", prose_pages(4), page_labels=labels)

    document = PdfParser().parse(path)

    assert [page.label for page in document.pages] == ["i", "ii", "1", "2"]


def test_pages_in_an_unnumbered_label_range_have_no_label(tmp_path: Path) -> None:
    labels = [(0, None, None), (1, "ARABIC", 1)]
    path = write_pdf(tmp_path / "cover.pdf", prose_pages(3), page_labels=labels)

    assert [page.label for page in PdfParser().parse(path).pages] == [None, "1", "2"]


def test_whitespace_in_page_labels_is_collapsed(tmp_path: Path) -> None:
    labels = [(0, None, None, "  "), (1, "ARABIC", 7, " Part\n  A ")]
    path = write_pdf(tmp_path / "padded.pdf", prose_pages(2), page_labels=labels)

    assert [page.label for page in PdfParser().parse(path).pages] == [None, "Part A 7"]


def test_page_labels_that_repeat_the_page_numbers_are_ignored(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "plain.pdf", prose_pages(2), page_labels=[(0, "ARABIC", 1)])

    assert [page.label for page in PdfParser().parse(path).pages] == [None, None]


def test_pages_have_no_label_when_the_pdf_stores_none(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "prose.pdf", prose_pages(2))

    assert [page.label for page in PdfParser().parse(path).pages] == [None, None]


def test_paragraph_breaks_are_recovered_from_line_spacing(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "prose.pdf", prose_pages(1))

    [page] = PdfParser().parse(path).pages

    paragraphs = page.text.split("\n\n")
    assert len(paragraphs) == 5
    assert paragraphs[0].startswith("Section 3 opens")
    assert paragraphs[1].startswith("The second paragraph")


def test_swedish_letters_survive_extraction(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "sv.pdf", [[["Räksmörgås på öländsk åker"]]])

    assert "Räksmörgås på öländsk åker" in PdfParser().parse(path).pages[0].text


def test_two_columns_are_read_one_after_the_other(tmp_path: Path) -> None:
    left = ["left one", "left two", "left three"]
    right = ["right one", "right two", "right three"]
    path = write_two_column_pdf(tmp_path / "paper.pdf", left, right)

    [page] = PdfParser().parse(path).pages

    assert page.text == "\n".join([*left, *right])


def test_tightly_set_words_stay_separate(tmp_path: Path) -> None:
    words = ["retrieval", "quality", "beyond", "existing", "methods"]
    path = write_tightly_spaced_pdf(tmp_path / "tight.pdf", words)

    [page] = PdfParser().parse(path).pages

    assert page.text.split() == words


def test_slightly_letter_spaced_words_stay_whole(tmp_path: Path) -> None:
    path = write_letter_spaced_pdf(tmp_path / "tracked.pdf", "Normalization", char_space=1.0)

    [page] = PdfParser().parse(path).pages

    assert page.text == "Normalization"


@pytest.mark.parametrize("angle", [90, -90])
def test_rotated_text_reads_correctly_and_follows_the_upright_text(
    tmp_path: Path, angle: int
) -> None:
    body = ["First body line", "Second body line", "Third body line"]
    path = write_pdf_with_rotated_stamp(tmp_path / "paper.pdf", body, "arXiv stamp 2021", angle)

    [page] = PdfParser().parse(path).pages

    assert page.text == "\n".join(body) + "\n\narXiv stamp 2021"


def test_blank_page_has_empty_text(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "blank.pdf", [[["Some text"]], [], [["More text"]]])

    pages = PdfParser().parse(path).pages

    assert [bool(page.text) for page in pages] == [True, False, True]
    assert pages[2].page_number == 3


def test_slide_deck_is_parsed_like_any_other_document(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "slides.pdf", slide_pages(2))

    pages = PdfParser().parse(path).pages

    assert len(pages) == 2
    assert "Lecture slide 2" in pages[1].text


def test_embedded_title_is_returned(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "t.pdf", prose_pages(1), title="Database Systems")

    assert PdfParser().parse(path).title == "Database Systems"


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"Title": ""},
        {"Title": "   "},
        {"Title": None},
        {"Title": "Microsoft Word - notes.docx"},
        {"Title": "Microsoft PowerPoint - lecture1.pptx"},
        {"Title": "untitled"},
        {"Title": "PowerPoint Presentation"},
    ],
)
def test_unusable_titles_are_ignored(metadata: dict[str, object] | None) -> None:
    assert usable_title(metadata) is None


@pytest.mark.parametrize(
    "title", ["Microsoft Word 2019 Step by Step", "PowerPoint for Engineers", "Untitled Songs"]
)
def test_real_titles_resembling_tool_defaults_are_kept(title: str) -> None:
    assert usable_title({"Title": title}) == title


def test_corrupt_file_raises_parse_error(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"not a pdf at all")

    with pytest.raises(ParseError, match=r"corrupt\.pdf"):
        PdfParser().parse(path)


def test_encrypted_file_raises_parse_error(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "locked.pdf", prose_pages(1), password="secret")

    with pytest.raises(ParseError, match=r"locked\.pdf is password-protected"):
        PdfParser().parse(path)


def test_join_lines_without_lines_is_empty() -> None:
    assert join_lines([]) == ""


def test_join_lines_with_single_line() -> None:
    assert join_lines([line("only", 100)]) == "only"


def test_join_lines_with_two_lines_compares_gap_to_line_height() -> None:
    assert join_lines([line("a", 100), line("b", 112)]) == "a\nb"
    assert join_lines([line("a", 100), line("b", 130)]) == "a\n\nb"


def test_column_change_does_not_turn_normal_lines_into_paragraphs() -> None:
    lines = [line("a", 700), line("b", 714), line("c", 100), line("d", 114)]

    assert join_lines(lines) == "a\nb\nc\nd"


def test_single_far_jump_on_a_short_page_is_not_the_typical_spacing() -> None:
    lines = [line("a", 700), line("b", 714), line("footer", 100)]

    assert join_lines(lines) == "a\nb\nfooter"


def test_text_stored_bottom_up_has_no_false_paragraphs() -> None:
    lines = [line("c", 128), line("b", 114), line("a", 100)]

    assert join_lines(lines) == "c\nb\na"


def test_subscript_steps_do_not_lower_the_paragraph_threshold() -> None:
    lines = [
        line("a", 100),
        line("sub", 103),
        line("b", 114),
        line("sub", 117),
        line("c", 128),
        line("d", 142),
    ]

    assert "\n\n" not in join_lines(lines)


def test_join_lines_splits_only_at_unusually_large_gaps() -> None:
    lines = [line("a", 100), line("b", 114), line("c", 128), line("d", 160), line("e", 174)]

    assert join_lines(lines) == "a\nb\nc\n\nd\ne"
