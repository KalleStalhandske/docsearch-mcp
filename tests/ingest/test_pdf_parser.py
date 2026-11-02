from pathlib import Path

import pytest

from docsearch.errors import ParseError
from docsearch.ingest.parsers import parser_for, supported_extensions
from docsearch.ingest.parsers.pdf import PdfParser, join_lines, usable_title
from tests.pdf_factory import prose_pages, slide_pages, write_pdf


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


def test_join_lines_splits_only_at_unusually_large_gaps() -> None:
    lines = [line("a", 100), line("b", 114), line("c", 128), line("d", 160), line("e", 174)]

    assert join_lines(lines) == "a\nb\nc\n\nd\ne"
