import os
from unittest.mock import patch

import pytest
from ollama._types import ChatResponse, Message

from core.ollama_service import OllamaService
from evals.answer_eval import (
    check_keywords,
    check_out_of_scope_refusal,
    check_source_citation,
    evaluate_answers,
)
from evals.retrieval_eval import build_bm25_retriever, load_golden_dataset
from rag.chunker import Chunk
from rag.retriever import BM25Retriever


def test_answer_eval_helper_checks():
    ok, recall, missing = check_keywords("Video Engineer with 5 openings", ["Video Engineer", "5"])
    assert ok is True
    assert recall == 1.0
    assert missing == []

    ok2, recall2, missing2 = check_keywords("Video Engineer role", ["Video Engineer", "Mumbai"])
    assert ok2 is False
    assert recall2 == 0.5
    assert missing2 == ["Mumbai"]

    assert check_source_citation("Based on Source: brief.pdf, there are 5 openings.", "brief.pdf") is True
    assert check_source_citation("There are 5 openings.", "brief.pdf") is False

    assert check_out_of_scope_refusal("This information is not in the documents.") is True
    assert check_out_of_scope_refusal("The stock price is $200.") is False


def test_evaluate_answers_with_mocked_ollama():
    chunks = [
        Chunk("brief::0", "brief.pdf", "Videowaves has 5 Video Engineer openings in Mumbai.", 0, 0, 52),
        Chunk("notes::0", "notes.md", "Master Mind means two or more people in harmony.", 0, 0, 48),
        Chunk("qa::0", "qa.txt", "Bug MX-001 allows unlimited digits in mobile field.", 0, 0, 51),
        Chunk("iot::0", "iot.pdf", "MQTT has lightweight advantages over COAP.", 0, 0, 42),
    ]
    retriever = BM25Retriever(chunks)
    dataset = [
        {
            "id": "t1",
            "type": "numeric",
            "question": "How many Video Engineer openings does Videowaves have?",
            "expected_source": "brief.pdf",
            "expected_answer_keywords": ["5", "Mumbai"],
        },
        {
            "id": "t2",
            "type": "out_of_scope",
            "question": "What is Apple stock price today?",
            "expected_source": None,
            "expected_answer_keywords": ["not in the documents"],
        },
        {
            "id": "t3",
            "type": "out_of_scope",
            "question": "Who won the 2026 World Cup?",
            "expected_source": None,
            "expected_answer_keywords": ["not in the documents"],
        },
    ]

    def fake_ollama_chat(**kwargs):
        prompt = kwargs["messages"][-1]["content"]
        question_part = prompt.split("Question:", 1)[-1]
        if "Videowaves" in question_part:
            text = "Videowaves has 5 Video Engineer openings in Mumbai (Source: brief.pdf)."
        elif "Apple" in question_part:
            text = "Not in the documents."
        else:
            # Simulate an ungrounded hallucinated answer to verify failure detection
            text = "Team X won 3-1."
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content=text))

    llm = OllamaService("llama3.1")
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
        report = evaluate_answers(retriever=retriever, llm_service=llm, dataset=dataset, top_k=2)

    assert report["in_scope_count"] == 1
    assert report["out_of_scope_count"] == 2
    assert report["keyword_all_pass_rate"] == 1.0
    assert report["source_citation_rate"] == 1.0
    assert report["out_of_scope_refusal_rate"] == 0.5


@pytest.mark.live_ollama
@pytest.mark.skipif(
    os.getenv("CI") == "true" or os.getenv("RUN_LIVE_OLLAMA") != "1",
    reason="Requires local Ollama with llama3.1; skipped in CI",
)
def test_live_answer_eval_with_ollama():
    dataset = load_golden_dataset()[:5]
    retriever = build_bm25_retriever()
    llm = OllamaService(os.getenv("OLLAMA_MODEL", "llama3.1"))
    report = evaluate_answers(retriever=retriever, llm_service=llm, dataset=dataset, top_k=3)
    assert report["in_scope_count"] >= 1
