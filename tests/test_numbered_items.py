import json
from pathlib import Path

from evals.retrieval_eval import build_bm25_retriever
from mcp_server import search_knowledge_base
from rag.retriever import extract_numbered_item, parse_numbered_item_query

REAL_CHUNK_0 = (
    "Question Bank  \n"
    "Module 1 Uncertainty \n"
    "Sr. No. Question \n"
    "1 Given below probability distribution, find P(~ Cavity | Toothache) \n"
    "2 “Bayes Theorem determines the probability of an event with uncertain knowledge.” \n"
    "Justify this statement with example. \n"
    "3 What are various criteria available for the decision makers to select according to their \n"
    "preferences under uncertainty? \n"
    "4 Explain Markov Decision Process Model. List applications of it. \n"
    "5 The probability that it will be sunny"
)

REAL_CHUNK_2 = (
    "Decision Process predicts outcomes using Reinforcement \n"
    "learning. \n"
    "8 Accuracy of a medical test for diabetes detection is 99%. Diabetes affects 1 in 10,000 \n"
    "people. Use Baye’s theorem to calculate the probability that a person who tests positive \n"
    "actually has diabetes. Interpret your result. \n"
    "9 Assume that the chances of a person having a skin disease are 40%."
)


def test_parse_numbered_item_query_variants():
    assert parse_numbered_item_query("What does question 8 in my question bank ask?") == 8
    assert parse_numbered_item_query("q8") == 8
    assert parse_numbered_item_query("What is Q.8?") == 8
    assert parse_numbered_item_query("item 3") == 3
    assert parse_numbered_item_query("problem 12") == 12
    assert parse_numbered_item_query("exercise 4") == 4
    assert parse_numbered_item_query("Explain Bayes theorem") is None


def test_extract_numbered_item_on_real_bayes_chunks():
    ext8, complete8 = extract_numbered_item(REAL_CHUNK_2, 8) or ("", False)
    assert complete8 is True
    assert "diabetes detection is 99%" in ext8
    assert "Assume that the chances" not in ext8

    ext5, complete5 = extract_numbered_item(REAL_CHUNK_0, 5) or ("", True)
    assert complete5 is False
    assert ext5 == "5 The probability that it will be sunny"

    assert extract_numbered_item(REAL_CHUNK_0, 8) is None
    assert extract_numbered_item(REAL_CHUNK_2, 99) is None


def test_bm25_numbered_item_search_and_mcp_tool_on_tracked_corpus():
    retriever = build_bm25_retriever(use_tracked_only=True)
    hits_q8 = retriever.search("What does question 8 in my question bank ask?", top_k=3)
    assert hits_q8
    assert hits_q8[0].source == "AIDS2 Question Bank for finals.pdf"
    assert hits_q8[0].chunk.chunk_index == 2
    assert "diabetes detection is 99%" in hits_q8[0].text

    assert retriever.search("What does question 99 in my question bank ask?", top_k=3) == []

    raw_q8 = search_knowledge_base("What does question 8 in my question bank ask?", top_k=3)
    parsed_q8 = json.loads(raw_q8)
    assert isinstance(parsed_q8, list) and parsed_q8
    assert "diabetes detection is 99%" in parsed_q8[0]["extracted_item"]

    raw_q99 = search_knowledge_base("What does question 99 in my question bank ask?", top_k=3)
    parsed_q99 = json.loads(raw_q99)
    assert parsed_q99["not_found"] is True
    assert "could not locate item 99" in parsed_q99["message"]
