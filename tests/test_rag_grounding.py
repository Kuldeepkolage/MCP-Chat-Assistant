from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, TextContent, Tool
from ollama._types import ChatResponse, Message

from core.chat import TOOL_SYSTEM_PROMPT
from core.grounding import (
    GROUNDING_NOTE,
    NO_RESULTS_MESSAGE,
    PRACTICE_QUESTIONS_NOTE,
    bayes_ppv,
    chunks_look_like_question_list,
    find_ungrounded_numbers,
    format_kb_sources,
    safe_eval_arithmetic,
)
from core.tools import ToolManager
from evals.retrieval_eval import build_bm25_retriever
from rag.chunker import Chunk
from rag.retriever import BM25Retriever


def test_bm25_drops_stopwords_zero_scores_and_relative_tail():
    chunks = [
        Chunk("a::0", "a.md", "Diabetes affects 1 in 10000 people with 99% medical test accuracy.", 0, 0, 68),
        Chunk("b::0", "b.md", "Diabetes screening guidelines and medical follow-up.", 0, 0, 52),
        Chunk("c::0", "c.md", "Unrelated gardening notes about watering tomatoes in summer.", 0, 0, 58),
    ]
    retriever = BM25Retriever(chunks)

    # Pure stopwords -> empty
    assert retriever.search("How are you", top_k=3) == []

    # Zero-score unrelated chunk is never returned
    results = retriever.search("diabetes medical test accuracy", top_k=3)
    sources = [r.source for r in results]
    assert "a.md" in sources
    assert "c.md" not in sources
    assert all(r.score > 0 for r in results)


def test_bm25_preserves_diabetes_original_and_paraphrase_and_rejects_nonsense():
    retriever = build_bm25_retriever(use_tracked_only=True)

    orig = retriever.search(
        "Accuracy of a medical test for diabetes detection is 99%. Diabetes affects 1 in 10,000 people.",
        top_k=3,
    )
    assert len(orig) >= 1
    assert any("diabetes" in r.text.lower() for r in orig)

    para = retriever.search("How common is diabetes and how accurate is the test?", top_k=3)
    assert len(para) >= 1
    assert any("diabetes" in r.text.lower() for r in para)

    # Off-topic / nonsense / greetings return no chunks
    assert retriever.search("How are you?", top_k=3) == []
    assert retriever.search("xyzzy blorf quux plugh", top_k=3) == []
    assert retriever.search("boiling point of liquid nitrogen in Kelvin", top_k=3) == []


async def test_tool_manager_adds_no_results_or_grounding_note_for_kb_search():
    mock_client = AsyncMock()
    mock_client.list_tools.return_value = [
        Tool(
            name="search_knowledge_base",
            description="Search KB",
            inputSchema={
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
        )
    ]

    tc = ChatResponse(
        model="llama3.1",
        message=Message(
            role="assistant",
            content="",
            tool_calls=[
                Message.ToolCall(
                    function=Message.ToolCall.Function(
                        name="search_knowledge_base",
                        arguments={"query": "anything", "top_k": 3},
                    )
                )
            ],
        ),
    )

    mock_client.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="[]")],
        isError=False,
    )
    empty_msgs = await ToolManager.execute_tool_requests({"doc_client": mock_client}, tc)
    assert empty_msgs[0]["content"] == NO_RESULTS_MESSAGE

    mock_client.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text='[{"source": "a.pdf", "text": "fact"}]')],
        isError=False,
    )
    hit_msgs = await ToolManager.execute_tool_requests({"doc_client": mock_client}, tc)
    import json as _json
    parsed = _json.loads(hit_msgs[0]["content"])
    assert parsed[0]["source"] == "a.pdf"


def test_deterministic_grounding_helpers():
    assert safe_eval_arithmetic("(0.99 * 0.0001) / (0.99 * 0.0001 + 0.01 * 0.9999)") == pytest.approx(0.00980392, rel=1e-4)
    with pytest.raises(ValueError):
        safe_eval_arithmetic("__import__('os').system('echo hi')")

    missing = bayes_ppv(prevalence=1 / 10000, sensitivity=0.99)
    assert missing["computable"] is False
    assert "false_positive_rate (or specificity)" in missing["missing"]

    full = bayes_ppv(prevalence=1 / 10000, sensitivity=0.99, false_positive_rate=0.01)
    assert full["computable"] is True
    assert full["ppv"] == pytest.approx(0.00980392, rel=1e-4)


def test_kb_grounding_and_no_results_wording_requirements():
    assert "practice questions" in TOOL_SYSTEM_PROMPT.lower()
    assert "no worked solution" in TOOL_SYSTEM_PROMPT.lower()
    assert "do not call them examples" in TOOL_SYSTEM_PROMPT.lower()
    assert "never invent numbers" in TOOL_SYSTEM_PROMPT.lower()
    assert "which values are missing" in TOOL_SYSTEM_PROMPT.lower()
    assert "one sentence" in TOOL_SYSTEM_PROMPT.lower()
    assert "without offering extra help" in TOOL_SYSTEM_PROMPT.lower()

    assert "practice questions" in GROUNDING_NOTE.lower()
    assert "no worked solution" in GROUNDING_NOTE.lower()
    assert "one sentence" in NO_RESULTS_MESSAGE.lower()
    assert "do not offer extra help" in NO_RESULTS_MESSAGE.lower()


def test_find_ungrounded_numbers_catches_invented_bayes_values():
    chunks = [
        "Accuracy of a medical test for diabetes detection is 99%. Diabetes affects 1 in 10,000 people."
    ]
    question = "According to my knowledge base, explain Bayes' theorem"

    # Grounded answer: only numbers from chunks
    assert find_ungrounded_numbers("The test has 99% accuracy and affects 1 in 10,000 people.", chunks, question) == []

    # Invented Bayes numbers from P4: 1%, 90%, 0.009, 0.111
    invented = "Assuming 1% prevalence and 90% sensitivity, 0.9*0.01/0.009 = 0.111."
    flagged = find_ungrounded_numbers(invented, chunks, question)
    assert "90" in flagged
    assert "0.009" in flagged
    assert "0.111" in flagged


def test_format_kb_sources_deterministic_and_empty_when_no_results():
    assert format_kb_sources([{"tool_name": "search_knowledge_base", "content": NO_RESULTS_MESSAGE}]) == ""
    assert format_kb_sources([{"tool_name": "read_doc_contents", "content": "hello"}]) == ""

    payload = (
        '[{"source": "AIDS2.pdf", "chunk_index": 0, "text": "x"}, '
        '{"source": "AIDS2.pdf", "chunk_index": 2, "text": "x2"}, '
        '{"source": "AIDS2.pdf", "chunk_index": 2, "text": "dup"}, '
        '{"source": "Brief.pdf", "chunk_index": 1, "text": "y"}]'
    )
    assert (
        format_kb_sources([{"tool_name": "search_knowledge_base", "content": payload}])
        == "Sources: AIDS2.pdf (chunks 0, 2), Brief.pdf (chunk 1)"
    )


def test_question_list_heuristic_fires_on_bayes_chunks_and_not_on_worked_solution():
    import json

    bayes_chunks = [
        {
            "source": "AIDS2 Question Bank for finals.pdf",
            "chunk_index": 0,
            "text": "Question Bank\nModule 1 Uncertainty\n1 Given below probability distribution, find P(~ Cavity | Toothache)",
        },
        {
            "source": "AIDS2 Question Bank for finals.pdf",
            "chunk_index": 2,
            "text": "8 Accuracy of a medical test for diabetes detection is 99%. Diabetes affects 1 in 10,000 people. Use Baye's theorem to calculate the probability.",
        },
    ]
    assert chunks_look_like_question_list(
        [{"tool_name": "search_knowledge_base", "content": json.dumps(bayes_chunks)}]
    ) is True

    worked_chunks = [
        {
            "source": "notes.md",
            "chunk_index": 0,
            "text": "Worked example: Step 1: P(D) = 0.0001. Answer: P(D|+) = 0.0098.",
        }
    ]
    assert chunks_look_like_question_list(
        [{"tool_name": "search_knowledge_base", "content": json.dumps(worked_chunks)}]
    ) is False
    assert "practice questions" in PRACTICE_QUESTIONS_NOTE.lower()
