from pathlib import Path

import pytest

from docsearch.ingest.cleaning import (
    build_vocabulary,
    clean_pages,
    join_hyphenated_words,
    normalize_whitespace,
    remove_repeated_edges,
)
from docsearch.ingest.parsers.base import ParsedPage
from docsearch.ingest.parsers.pdf import PdfParser
from docsearch.text import normalize_unicode
from tests.pdf_factory import pages_with_header_and_footer, slide_pages, write_pdf


def body(number: int) -> str:
    return f"Distinct body sentence {'x' * number}."


def stripped(pages: list[str]) -> list[str]:
    return [page.strip() for page in remove_repeated_edges(pages)]


def test_ligatures_are_expanded() -> None:
    assert normalize_unicode("e\ufb03cient \ufb01le \ufb00") == "efficient file ff"


def test_swedish_letters_are_composed() -> None:
    assert normalize_unicode("a\u030angstro\u0308m") == "ångström"


def test_superscripts_keep_their_meaning() -> None:
    assert normalize_unicode("O(n\u00b2) and 10\u00b2") == "O(n\u00b2) and 10\u00b2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("exam-\nple", "example"),
        ("för-\nsäkring", "försäkring"),
        ("normal\u2010\nform", "normalform"),
        ("hy\u00ad\nphen", "hyphen"),
        ("in\u00adside", "inside"),
        ("e\u00ad\nfficient", "efficient"),
        ("Hy\u00ad\nPhen", "HyPhen"),
        ("Exam-\nple", "Example"),
    ],
)
def test_words_split_at_line_breaks_are_joined(text: str, expected: str) -> None:
    assert join_hyphenated_words(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "IT-\nsystem",
        "e-\npost",
        "Boyce-\nCodd",
        "3-\nnormal",
        "word-\n2",
        "well-known",
        "dash -\nnext",
        "hälso-\noch sjukvård",
        "in-\noch utmatning",
        "first-\nand second-order",
        "för-\neller efterarbete",
        "the-\nand",
    ],
)
def test_real_hyphens_are_kept(text: str) -> None:
    assert join_hyphenated_words(text) == text


def test_word_ending_like_a_former_conjunction_is_joined() -> None:
    assert join_hyphenated_words("gemen-\nsamt") == "gemensamt"


def test_known_word_ending_in_a_conjunction_is_joined() -> None:
    vocabulary = build_vocabulary(["a photo here"])

    assert join_hyphenated_words("pho-\nto", vocabulary) == "photo"
    assert join_hyphenated_words("pho-\nto") == "pho-\nto"


def test_consecutive_line_breaks_are_all_joined() -> None:
    assert join_hyphenated_words("con-\ntin-\nued") == "continued"


def test_long_compound_seen_elsewhere_keeps_its_hyphen() -> None:
    vocabulary = build_vocabulary(["the state-of-the-art method"])

    assert join_hyphenated_words("state-of-the-\nart", vocabulary) == "state-of-the-\nart"


def test_compound_seen_elsewhere_with_hyphen_keeps_it() -> None:
    vocabulary = build_vocabulary(["a write-ahead log"])

    assert join_hyphenated_words("write-\nahead", vocabulary) == "write-\nahead"


def test_joined_form_seen_elsewhere_wins_over_hyphenated_form() -> None:
    vocabulary = build_vocabulary(["a data-base", "the database"])

    assert join_hyphenated_words("data-\nbase", vocabulary) == "database"


def test_vocabulary_normalizes_case_and_hyphen_characters() -> None:
    assert build_vocabulary(["Two\u2010Phase commit"]) == {"two-phase", "commit"}


def test_whitespace_is_normalized() -> None:
    text = "  first   line\t here  \n\n\n\n second\u00a0line \n"

    assert normalize_whitespace(text) == "first line here\n\nsecond line"


def test_single_newlines_are_preserved_for_lists_and_tables() -> None:
    assert normalize_whitespace("- one\n- two") == "- one\n- two"


def test_repeated_headers_and_footers_are_removed_after_their_first_copy() -> None:
    pages = [f"Course Title\n{body(i)}\nConfidential" for i in range(1, 6)]

    assert stripped(pages) == [
        f"Course Title\n{body(1)}\nConfidential",
        *(body(i) for i in range(2, 6)),
    ]


@pytest.mark.parametrize(
    "footer",
    ["Page {} of 5", "Sida {} av 5", "{}", "Department of Computer Science, Uppsala, 2026 - {}"],
)
def test_footers_with_page_numbers_are_removed(footer: str) -> None:
    pages = [f"{body(i)}\n{footer.format(i)}" for i in range(1, 6)]

    assert stripped(pages)[1:] == [body(i) for i in range(2, 6)]


def test_only_bare_page_numbers_are_removed_from_every_page() -> None:
    pages = [f"{body(i)}\n{i}" for i in range(1, 6)]

    assert stripped(pages) == [body(i) for i in range(1, 6)]


def test_page_number_on_the_second_line_from_the_edge_is_removed() -> None:
    pages = [f"{body(i)}\n{i}\nConfidential" for i in range(1, 6)]

    assert stripped(pages)[1:] == [body(i) for i in range(2, 6)]


def test_alternating_numbered_textbook_headers_are_removed() -> None:
    pages = [
        f"{f'Database Systems {i}' if i % 2 else f'{i} Normalization'}\n{body(i)}"
        for i in range(1, 11)
    ]

    cleaned = stripped(pages)

    assert cleaned[0] == f"Database Systems 1\n{body(1)}"
    assert cleaned[1] == f"2 Normalization\n{body(2)}"
    assert cleaned[2:] == [body(i) for i in range(3, 11)]


def test_heading_numbered_like_the_pages_cannot_be_told_from_a_page_number() -> None:
    pages = [f"Uppgift {i}\n{body(i)}" for i in range(1, 6)]

    assert stripped(pages)[1:] == [body(i) for i in range(2, 6)]


def test_very_long_digit_runs_do_not_fail() -> None:
    pages = [f"{body(i)}\n{'9' * 5000}{i}" for i in range(1, 6)]

    assert len(remove_repeated_edges(pages)) == 5


def test_printed_page_numbers_may_be_offset_from_the_physical_page() -> None:
    pages = [f"{body(i)}\nSida {i + 100}" for i in range(1, 6)]

    assert stripped(pages)[1:] == [body(i) for i in range(2, 6)]


def test_alternating_running_headers_are_removed() -> None:
    pages = [f"{'Odd head' if i % 2 else 'Even head'}\n{body(i)}" for i in range(1, 11)]

    cleaned = stripped(pages)

    assert cleaned[0] == f"Odd head\n{body(1)}"
    assert cleaned[1] == f"Even head\n{body(2)}"
    assert cleaned[2:] == [body(i) for i in range(3, 11)]


@pytest.mark.parametrize(
    "lines",
    [
        ["Uppgift 3", "Uppgift 7", "Uppgift 8", "Uppgift 12", "Uppgift 20"],
        ["2024-03-01", "2024-03-08", "2024-03-15", "2024-03-22", "2024-04-01"],
        ["12 45 78", "90 11 23", "14 88 31", "62 30 57", "71 19 44"],
        ["Total 120 340", "Total 90 410", "Total 75 220", "Total 300 15", "Total 8 64"],
    ],
)
def test_lines_with_numbers_unrelated_to_the_page_are_kept(lines: list[str]) -> None:
    pages = [f"{body(i)}\n{line}" for i, line in enumerate(lines, start=1)]

    assert stripped(pages) == pages


def test_table_row_above_a_page_number_is_kept() -> None:
    pages = [f"{body(i)}\n{i * 7} {i * 13}\n{i}" for i in range(1, 6)]

    assert stripped(pages) == [f"{body(i)}\n{i * 7} {i * 13}" for i in range(1, 6)]


def test_repeated_slide_title_in_a_ten_page_deck_is_kept() -> None:
    titles = {0: "Exempel", 1: "Exempel", 4: "Exempel", 7: "Exempel"}
    pages = [f"{titles.get(i, f'Topic {"x" * i}')}\n{body(i)}" for i in range(10)]

    assert stripped(pages) == pages


def test_three_of_five_pages_is_not_enough_in_a_short_document() -> None:
    pages = [
        f"Normalisering\n{body(1)}",
        f"Normalisering\n{body(2)}",
        f"Normalisering\n{body(3)}",
        body(4),
        body(5),
    ]

    assert stripped(pages) == pages


@pytest.mark.parametrize(("indexes", "total"), [((0, 2, 4), 5), ((0, 2, 4, 8), 10)])
def test_few_occurrences_on_one_page_parity_are_kept(indexes: tuple[int, ...], total: int) -> None:
    pages = [
        f"{'Exempel' if i in indexes else f'Topic {"x" * i}'}\n{body(i)}" for i in range(total)
    ]

    assert stripped(pages) == pages


def test_three_pages_with_the_same_header_are_cleaned() -> None:
    pages = [f"Course Title\n{body(i)}" for i in range(1, 4)]

    assert stripped(pages)[1:] == [body(2), body(3)]


def test_repeated_lines_in_the_middle_of_a_page_are_kept() -> None:
    pages = [
        f"Top {'a' * i}\nsecond {'b' * i}\nRepeated\nthird {'c' * i}\nend {'d' * i}"
        for i in range(1, 6)
    ]

    assert all("Repeated" in page for page in remove_repeated_edges(pages))


def test_lines_on_too_few_pages_are_kept() -> None:
    pages = ["Shared\nfirst", "Shared\nsecond", *[body(i) for i in range(1, 9)]]

    assert remove_repeated_edges(pages) == pages


def test_short_documents_are_left_alone() -> None:
    pages = ["Same line\nfirst", "Same line\nsecond"]

    assert remove_repeated_edges(pages) == pages


def test_blank_pages_do_not_count_towards_the_ratio() -> None:
    pages = [*(f"Head\n{body(i)}" for i in range(1, 5)), *([""] * 20)]

    assert remove_repeated_edges(pages)[1].strip() == body(2)


def test_repeated_line_after_a_unique_first_line_is_kept() -> None:
    pages = [f"Unique {'a' * i}\nRepeated\nbody {'b' * i}\nend {'c' * i}" for i in range(1, 6)]

    assert remove_repeated_edges(pages) == pages


def test_page_is_kept_when_all_of_its_lines_look_repeated() -> None:
    pages = [f"Slide {i}" for i in range(1, 6)]

    assert remove_repeated_edges(pages) == pages


def test_numbered_subtitle_survives_when_only_the_slide_counter_is_removed() -> None:
    pages = [f"Lecture slide {i}\nPipelining stage {i}\nBullet {'x' * i}" for i in range(1, 6)]

    cleaned = stripped(pages)

    assert all(f"Pipelining stage {i}" in page for i, page in enumerate(cleaned, start=1))
    assert all(f"Bullet {'x' * i}" in page for i, page in enumerate(cleaned, start=1))


def test_generated_slide_deck_keeps_its_text(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "slides.pdf", slide_pages(6))

    pages = clean_pages(PdfParser().parse(path).pages)

    assert all(f"Pipelining stage {page.page_number}" in page.text for page in pages)


def test_clean_pages_keeps_numbering_and_empties_blank_pages() -> None:
    pages = [
        ParsedPage(page_number=1, text="Some   exam- \nple text"),
        ParsedPage(page_number=2, text="   \n "),
    ]

    assert clean_pages(pages) == [
        ParsedPage(page_number=1, text="Some example text"),
        ParsedPage(page_number=2, text=""),
    ]


def test_clean_pages_uses_the_whole_document_as_vocabulary() -> None:
    pages = [
        ParsedPage(page_number=1, text="the write-\nahead log"),
        ParsedPage(page_number=2, text="a write-ahead log"),
    ]

    assert "write-\nahead" in clean_pages(pages)[0].text


def test_generated_pdf_with_headers_and_footers_is_cleaned(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "headers.pdf", pages_with_header_and_footer(5))

    pages = clean_pages(PdfParser().parse(path).pages)

    assert "Course Compendium" in pages[0].text
    for number, page in enumerate(pages, start=1):
        assert f"Unique body text number {number}" in page.text
        if number > 1:
            assert page.text.startswith(f"Unique body text number {number}")
            assert "Department of Computer Science" not in page.text


def test_clean_pages_labels_pages_with_numbers_that_cleaning_removes() -> None:
    pages = [
        ParsedPage(page_number=index, text=f"{body(index)}\n\n{index + 20}")
        for index in range(1, 6)
    ]

    cleaned = clean_pages(pages)

    assert [page.label for page in cleaned] == ["21", "22", "23", "24", "25"]
    assert all(page.text == body(page.page_number) for page in cleaned)


def test_clean_pages_prefers_labels_from_the_parser() -> None:
    pages = [
        ParsedPage(page_number=index, text=f"{body(index)}\n\n{index + 20}", label=f"A-{index}")
        for index in range(1, 4)
    ]

    assert [page.label for page in clean_pages(pages)] == ["A-1", "A-2", "A-3"]
