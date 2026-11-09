from docsearch.ingest.page_labels import detect_page_labels


def book_page(header: str, footer: str = "", body: str = "Body text of the page.") -> str:
    return "\n".join(line for line in (header, "", body, "", footer) if line)


def test_numbers_at_the_end_of_running_headers_are_found() -> None:
    pages = [book_page(f"6.3 Programming {number + 22}") for number in range(1, 6)]

    assert detect_page_labels(pages) == ["23", "24", "25", "26", "27"]


def test_numbers_at_the_start_of_headers_and_in_footers_are_found() -> None:
    pages = [
        book_page(f"{number} Chapter One") if number % 2 else book_page("", footer=str(number))
        for number in range(10, 16)
    ]

    assert detect_page_labels(pages) == [str(number) for number in range(10, 16)]


def test_roman_numerals_and_online_chapter_numbers_are_found() -> None:
    front = [book_page(f"Contents {numeral}") for numeral in ("xi", "xii", "xiii")]
    online = [book_page(f"Embedded Systems 542.e{number}") for number in range(5, 8)]

    assert detect_page_labels(front + online) == ["xi", "xii", "xiii", "542.e5", "542.e6", "542.e7"]


def test_a_number_without_agreeing_neighbours_is_ignored() -> None:
    pages = [
        book_page("Introduction 7"),
        book_page("Figure 3.2 shows the result"),
        book_page("Results 2"),
    ]

    assert detect_page_labels(pages) == [None, None, None]


def test_pages_without_a_header_keep_no_label_between_numbered_ones() -> None:
    pages = [
        book_page("Chapter 1 10"),
        book_page("Chapter 1 11"),
        book_page("CHAPTER TWO"),
        book_page("Chapter 2 13"),
        book_page("Chapter 2 14"),
    ]

    assert detect_page_labels(pages) == ["10", "11", None, "13", "14"]


def test_an_offset_that_changes_partway_is_followed() -> None:
    before = [book_page(f"Part A {number}") for number in range(1, 4)]
    after = [book_page(f"Part B {number}") for number in range(100, 103)]

    assert detect_page_labels(before + after) == ["1", "2", "3", "100", "101", "102"]


def test_distant_pages_do_not_support_each_other() -> None:
    pages = [book_page("Header 5"), *[book_page("No number") for _ in range(20)], book_page("26")]
    pages.append(book_page("Header 27"))

    labels = detect_page_labels(pages)

    assert labels[0] is None
    assert labels[-2:] == [None, None]


def test_empty_pages_have_no_label() -> None:
    assert detect_page_labels(["", "  \n "]) == [None, None]


def test_numbers_between_dashes_are_found() -> None:
    pages = [book_page("", footer=f"\N{EN DASH} {number} \N{EN DASH}") for number in range(3, 7)]

    assert detect_page_labels(pages) == ["3", "4", "5", "6"]


def test_uppercase_roman_numerals_keep_their_case() -> None:
    pages = [book_page(f"Preface {numeral}") for numeral in ("IX", "X", "XI")]

    assert detect_page_labels(pages) == ["IX", "X", "XI"]


def test_page_n_of_m_footers_are_found_in_english_and_swedish() -> None:
    english = [book_page("", footer=f"Page {number} of 4") for number in range(1, 5)]
    swedish = [book_page("", footer=f"Sida {number} av 4") for number in range(1, 5)]

    assert detect_page_labels(english) == ["1", "2", "3", "4"]
    assert detect_page_labels(swedish) == ["1", "2", "3", "4"]
