from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import TextContent
from ollama._types import ChatResponse, Message

from core.chat import Chat
from core.ollama_service import OllamaService
from core.router import CONTINUE_COMPLETE_MESSAGE, is_bare_continue_query

BARE_CONTINUE_PHRASINGS = [
    "continue",
    "Continue.",
    "please continue",
    "continue please",
    "go on",
    "Go on!",
    "keep going",
    "more",
    "more?",
    "go ahead",
    "carry on",
    "tell me more",
]

NON_CONTINUE_PHRASINGS = [
    "continue with question 8",
    "continue explaining DNS",
    "go on about Bayes theorem",
    "keep going with the next example",
    "tell me more about TCP",
    "give me more details on deposition.md",
    "more examples please",
    "what is DNS?",
    "Read deposition.md",
    "According to my knowledge base, explain Bayes",
    "Hello",
    "continue reading report.pdf",
]


def test_bare_continue_phrasings_at_least_10_each_way():
    assert len(BARE_CONTINUE_PHRASINGS) >= 10
    assert len(NON_CONTINUE_PHRASINGS) >= 10
    for q in BARE_CONTINUE_PHRASINGS:
        assert is_bare_continue_query(q) is True, f"Should match bare continue: {q!r}"
    for q in NON_CONTINUE_PHRASINGS:
        assert is_bare_continue_query(q) is False, f"Should NOT match bare continue: {q!r}"


@pytest.mark.asyncio
async def test_continue_after_complete_and_deterministic_replies_uses_zero_generations():
    def fake_ollama(**kwargs):
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="Tokyo is the capital of Japan."),
            done_reason="stop",
        )

    from mcp.types import CallToolResult, Tool

    client = AsyncMock()
    client.list_tools.return_value = [
        Tool(name="read_doc_contents", description="read", inputSchema={"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]})
    ]
    client.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="Deposition text.")],
        isError=False,
    )
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})

    async def _list_docs():
        return ["deposition.md"]

    chat.list_docs_ids = _list_docs  # type: ignore[attr-defined]

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama) as mock_chat:
        r1 = await chat.run("What is the capital of Japan?")
        assert "Tokyo" in r1
        assert mock_chat.call_count == 1

        # Complete reply -> continue returns deterministic message with 0 extra LLM calls
        r2 = await chat.run("continue")
        assert r2 == CONTINUE_COMPLETE_MESSAGE
        assert chat.last_turn_metrics["generations"] == 0
        assert chat.last_turn_metrics["route_reason"] == "continue_complete_guard"
        assert mock_chat.call_count == 1

        # Deterministic verbatim read -> continue also returns deterministic message with 0 LLM calls
        r3 = await chat.run("Read deposition.md")
        assert r3 == "Deposition text."
        r4 = await chat.run("go on")
        assert r4 == CONTINUE_COMPLETE_MESSAGE
        assert chat.last_turn_metrics["generations"] == 0
        assert mock_chat.call_count == 1


@pytest.mark.asyncio
async def test_continue_after_truncated_reply_and_continue_with_new_content_both_call_model():
    calls = 0

    def fake_ollama(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ChatResponse(
                model="llama3.1",
                message=Message(role="assistant", content="Part 1 of DNS explanation"),
                done_reason="length",
            )
        if calls == 2:
            return ChatResponse(
                model="llama3.1",
                message=Message(role="assistant", content="Part 2 of DNS explanation."),
                done_reason="stop",
            )
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="Here is question 8."),
            done_reason="stop",
        )

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        r1 = await chat.run("Explain DNS")
        assert "answer cut at the length limit" in r1
        assert chat._last_reply_truncated is True

        r2 = await chat.run("continue")
        assert r2 == "Part 2 of DNS explanation."
        assert chat.last_turn_metrics["generations"] == 1
        assert chat._last_reply_truncated is False

        # Now last reply is complete, but user adds new content -> still goes to model
        r3 = await chat.run("continue with question 8")
        assert r3 == "Here is question 8."
        assert chat.last_turn_metrics["generations"] == 1
