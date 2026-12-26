import numpy as np
import pytest

from mfrules.answer import NOT_FOUND, check, cited_numbers
from mfrules.search import Searcher, fuse

CHUNKS = [
    {"id": "a", "document": "D", "label": "Reg 1", "heading": "Redemption", "text": "Pay within three working days."},
    {"id": "b", "document": "D", "label": "Reg 2", "heading": "Expenses", "text": "The limit is 2.10 per cent."},
    {"id": "c", "document": "D", "label": "Reg 3", "heading": "Trustees", "text": "Trustees meet every two months."},
]


@pytest.fixture
def searcher():
    # The stand-in embedder always points at chunk "c", so tests can tell the searches apart.
    return Searcher(CHUNKS, np.eye(3), lambda texts, is_query: [[0.1, 0.2, 0.9]] * len(texts))


def test_keyword_search_finds_exact_words(searcher):
    assert searcher.search("expenses limit", "keyword", 1)[0]["id"] == "b"


def test_semantic_search_uses_vectors(searcher):
    assert searcher.search("anything", "semantic", 1)[0]["id"] == "c"


def test_fusion_rewards_items_both_lists_agree_on():
    assert fuse([["x", "y"], ["z", "y"]])[0] == "y"


def test_mismatched_index_is_rejected():
    with pytest.raises(ValueError):
        Searcher(CHUNKS, np.eye(2), None)


def test_citations_are_read_singly_and_in_groups():
    assert cited_numbers("A [2]. B [1, 3]. C [2].") == [2, 1, 3]


def test_number_missing_from_the_cited_source_is_flagged():
    result = check("The limit is 2.25 per cent [2].", CHUNKS)
    assert result["unsupported_numbers"] == ["2.25"]
    assert check("The limit is 2.1 per cent [2].", CHUNKS)["unsupported_numbers"] == []


def test_citation_to_a_source_that_does_not_exist_is_flagged():
    assert check("Yes [9].", CHUNKS)["invalid_citations"] == [9]


def test_refusal_is_recognised():
    assert check(NOT_FOUND, CHUNKS)["refused"]


def test_mark_needs_the_fact_and_the_right_clause():
    from mfrules.evaluate import mark

    question = {"facts": [r"\b(3|three)\b"], "clauses": ["master:1"]}
    sources = [{"clause": "master:1"}, {"clause": "master:2"}]
    right = {"answer": "Within three working days [1].", "refused": False, "cited": [1], "sources": sources}
    assert mark(question, right) == {"facts_right": True, "cites_right_clause": True}
    # A citation number must not be read as the fact itself.
    wrong = {"answer": "Soon [3].", "refused": False, "cited": [2], "sources": sources}
    assert mark(question, wrong) == {"facts_right": False, "cites_right_clause": False}


def test_spelled_out_numbers_count_as_numbers():
    from mfrules.answer import numbers_in

    assert numbers_in("seventy-five per cent, fifteen days, 1,250 crore") >= {"75", "15", "1250"}


def test_unrelated_question_never_reaches_the_language_model(searcher):
    from mfrules.answer import answer

    searcher.embed = lambda texts, is_query: [[1.0, 1.0, 1.0]]  # cosine 0.577 to every chunk
    result = answer("Will it rain?", searcher, chat=None)
    assert result["refused"] and not result["asked_model"]


def test_a_spelled_out_number_is_read_whole():
    from mfrules.answer import numbers_in

    assert numbers_in("Thirty-five crore and twenty days, or 2.50%") == {"35", "20", "2.5"}
