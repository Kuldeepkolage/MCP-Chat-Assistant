from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.chat import Chat, CONCISE_SUFFIX, TRUNCATION_NOTE
from core.ollama_service import OllamaService
from main import parse_args


async def test_concise_default_passes_num_predict_and_instruction():
    captured = []

    def fake_ollama(**kwargs):
        captured.append(kwargs)
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="Short answer."))

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("What is DNS?")

    assert len(captured) == 1
    assert captured[0]["options"]["num_predict"] == Chat.DEFAULT_NUM_PREDICT
    assert CONCISE_SUFFIX in captured[0]["messages"][0]["content"]


async def test_concise_disabled_via_env_or_flag_removes_num_predict(monkeypatch):
    monkeypatch.setenv("CONCISE_ANSWERS", "0")
    captured = []

    def fake_ollama(**kwargs):
        captured.append(kwargs)
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="Detailed answer."))

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("What is DNS?")

    assert "options" not in captured[0] or "num_predict" not in captured[0].get("options", {})
    assert CONCISE_SUFFIX not in captured[0]["messages"][0]["content"]

    ns = parse_args(["--no-concise"])
    assert ns.no_concise is True


async def test_truncation_done_reason_length_appends_note_and_continue_works():
    observed_calls = []

    def fake_ollama(**kwargs):
        observed_calls.append(list(kwargs["messages"]))
        if len(observed_calls) == 1:
            return ChatResponse(
                model="llama3.1",
                message=Message(role="assistant", content="TCP uses a three-way handshake"),
                done_reason="length",
            )
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="SYN, SYN-ACK, ACK."),
            done_reason="stop",
        )

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={})
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        ans1 = await chat.run("Explain TCP")
        assert TRUNCATION_NOTE in ans1
        ans2 = await chat.run("continue")
        assert "SYN-ACK" in ans2

    # Turn 2 sees Turn 1's partial answer in history
    assert any("three-way handshake" in m.get("content", "") for m in observed_calls[1])


async def test_truncation_appends_note_in_multi_iteration_tool_turn():
    from unittest.mock import AsyncMock
    from mcp.types import CallToolResult, TextContent, Tool

    calls = 0

    def fake_ollama(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="search_knowledge_base",
                                arguments={"query": "Bayes theorem", "top_k": 3},
                            )
                        )
                    ],
                ),
                eval_count=29,
                done_reason="stop",
            )
        # Second generation stops right at the 180-token num_predict cap
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="Bayes theorem determines event probability"),
            eval_count=180,
            done_reason="stop",
        )

    client = AsyncMock()
    client.list_tools.return_value = [
        Tool(name="search_knowledge_base", description="search", inputSchema={"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]})
    ]
    client.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text='[{"source": "AIDS2.pdf", "chunk_index": 0, "score": 10.0, "text": "Bayes Theorem"}]')],
        isError=False,
    )

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client}, num_predict=180)
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        ans = await chat.run("According to my knowledge base, explain Bayes' theorem")

    assert TRUNCATION_NOTE in ans
    assert "Sources: AIDS2.pdf (chunk 0)" in ans
    assert chat.last_turn_metrics["generations"] == 2
    assert chat.last_turn_metrics["truncated"] is True
    assert chat._last_reply_truncated is True
