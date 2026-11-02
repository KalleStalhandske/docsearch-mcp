import pytest

from docsearch.errors import DocumentNotFoundError
from docsearch.retrieval.keyword import KeywordRetriever, build_match_expression
from docsearch.store.repository import Repository


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("pipelining", '"pipelining"'),
        ("3NF vs BCNF", '"3NF" OR "vs" OR "BCNF"'),
        ("Boyce-Codd", '"Boyce" OR "Codd"'),
        ("räksmörgås", '"räksmörgås"'),
        ("NOT this OR that", '"NOT" OR "this" OR "OR" OR "that"'),
        ('"quoted" text*', '"quoted" OR "text"'),
        ("column:value", '"column" OR "value"'),
        ("ra\u0308ksmo\u0308rga\u030as", '"räksmörgås"'),
        ("\ufb01le", '"file"'),
    ],
)
def test_match_expressions_quote_every_term(query: str, expected: str) -> None:
    assert build_match_expression(query) == expected


@pytest.mark.parametrize("query", ["", "   ", "***", '"":()-^', "?!"])
def test_queries_without_terms_have_no_expression(query: str) -> None:
    assert build_match_expression(query) is None


@pytest.mark.parametrize(
    "query",
    [
        'unbalanced "quote',
        "trailing AND",
        "OR",
        "NEAR(a b)",
        "col:umn",
        "^start",
        "a* (b",
        "-minus +plus",
        "{a b}",
        "semi;colon' --",
        "a\x00b",
        "_",
        "foo_bar",
        "\ud800",
        " ".join(f"term{i}" for i in range(5000)),
    ],
)
def test_fts5_syntax_in_queries_cannot_cause_errors(indexed: Repository, query: str) -> None:
    assert isinstance(KeywordRetriever(indexed).search(query, 5), list)


def test_finds_chunks_containing_the_terms(indexed: Repository) -> None:
    [result] = KeywordRetriever(indexed).search("pipelining", 5)

    assert result.chunk.file_name == "processors.pdf"
    assert result.chunk.page_number == 1


def test_matches_any_term_of_a_natural_language_question(indexed: Repository) -> None:
    results = KeywordRetriever(indexed).search("what does hashing mean exactly", 5)

    assert [r.chunk.page_number for r in results] == [3]


def test_chunks_with_more_terms_rank_higher(indexed: Repository) -> None:
    results = KeywordRetriever(indexed).search("pipeline stalls branch stages", 5)

    assert results[0].chunk.text.startswith("Branch prediction")


def test_k_limits_results(indexed: Repository) -> None:
    assert len(KeywordRetriever(indexed).search("the form a", 1)) == 1


def test_document_filter_matches_part_of_a_name(indexed: Repository) -> None:
    query = "normal normalisering stages"

    results = KeywordRetriever(indexed).search(query, 5, document="SVENSKA")

    assert {r.chunk.file_name for r in results} == {"svenska.pdf"}


def test_unknown_document_filter_is_an_error(indexed: Repository) -> None:
    with pytest.raises(DocumentNotFoundError, match="missing"):
        KeywordRetriever(indexed).search("normal", 5, document="missing")


def test_no_matches_is_an_empty_list(indexed: Repository) -> None:
    assert KeywordRetriever(indexed).search("xylophone", 5) == []


@pytest.mark.parametrize("k", [0, -1, 5000])
def test_invalid_k_is_rejected(indexed: Repository, k: int) -> None:
    with pytest.raises(ValueError, match="k must be"):
        KeywordRetriever(indexed).search("normal", k)


def test_query_without_terms_returns_nothing(indexed: Repository) -> None:
    assert KeywordRetriever(indexed).search("***", 5) == []


def test_decomposed_query_finds_composed_text(indexed: Repository) -> None:
    [result] = KeywordRetriever(indexed).search("fo\u0308r", 5)

    assert result.chunk.file_name == "svenska.pdf"
