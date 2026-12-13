import json
import time
from unittest.mock import AsyncMock, patch

from mcp.types import CallToolResult, TextContent, Tool
from ollama._types import ChatResponse, Message

from core.chat import Chat
from core.cli_chat import CliChat
from core.ollama_service import OllamaService


def make_text_response(text: str) -> ChatResponse:
    return ChatResponse(model="llama3.1", message=Message(role="assistant", content=text))


def make_tool_call_response(name: str, arguments: dict) -> ChatResponse:
    return ChatResponse(
        model="llama3.1",
        message=Message(
            role="assistant",
            content="",
            tool_calls=[
                Message.ToolCall(
                    function=Message.ToolCall.Function(name=name, arguments=arguments)
                )
            ],
        ),
    )


async def test_kb_turn_sends_tool_messages_within_turn_and_compacts_after():
    client = AsyncMock()
    client.list_tools.return_value = [
        Tool(
            name="search_knowledge_base",
            description="Search KB",
            inputSchema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        )
    ]
    client.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text=json.dumps([{"source": "a.pdf", "text": "X " * 800}]))],
        isError=False,
    )

    observed_calls = []

    def fake_ollama(**kwargs):
        observed_calls.append(list(kwargs["messages"]))
        if len(observed_calls) == 1:
            return make_tool_call_response("search_knowledge_base", {"query": "Bayes"})
        if len(observed_calls) == 2:
            return make_text_response("Bayes theorem is in a.pdf.")
        return make_text_response("Follow-up answered.")

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        ans1 = await chat.run("According to my knowledge base, explain Bayes' theorem")
        assert "Bayes" in ans1
        # Within the turn, iteration 2 received the tool message
        assert any(m.get("role") == "tool" for m in observed_calls[1])
        # After turn finishes, no tool or tool_calls messages remain in history
        assert len(chat.messages) == 2
        assert chat.messages[0] == {"role": "user", "content": "According to my knowledge base, explain Bayes' theorem"}
        assert chat.messages[1]["role"] == "assistant"
        assert chat.messages[1]["content"].startswith("Bayes theorem is in a.pdf.")
        assert "Sources: a.pdf" in chat.messages[1]["content"]
        # Next turn does not pay the 1000-token tool payload
        await chat.run("Hello")
        assert not any(m.get("role") == "tool" for m in observed_calls[2])


async def test_at_file_context_is_kept_for_its_own_turn_only():
    client = AsyncMock()
    client.list_tools.return_value = []

    async def read_resource(uri: str):
        if uri == "docs://documents":
            return ["deposition.md"]
        return "Very long deposition text " * 100

    client.read_resource.side_effect = read_resource
    observed_calls = []

    def fake_ollama(**kwargs):
        observed_calls.append(list(kwargs["messages"]))
        return make_text_response("Summary of deposition.")

    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("Tell me about @deposition.md")
        await chat.run("What is DNS?")

    # Turn 1 had <context>
    assert "<context>" in observed_calls[0][-1]["content"]
    # Turn 2 history no longer carries the giant <context> block
    assert all("<context>" not in m.get("content", "") for m in observed_calls[1])
    assert chat.messages[0] == {"role": "user", "content": "Tell me about @deposition.md"}


async def test_token_budget_trims_oldest_turns_and_always_keeps_newest_message():
    chat = Chat(
        llm_service=OllamaService("llama3.1"),
        clients={},
        max_history_tokens=60,
    )
    with patch("core.ollama_service.ollama.chat", return_value=make_text_response("ok " * 20)):
        await chat.run("First old question " * 10)
        await chat.run("Second old question " * 10)
        await chat.run("Newest question")

    assert any(m["content"] == "Newest question" for m in chat.messages if m["role"] == "user")
    assert all("First old question" not in m["content"] for m in chat.messages)


async def test_dns_followup_preserves_context_and_timeout_is_excluded():
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={}, request_timeout=0.05)

    def fake_ollama(**kwargs):
        latest = kwargs["messages"][-1]["content"]
        if "slow" in latest:
            time.sleep(0.2)
            return make_text_response("late")
        if "DNS" in latest:
            return make_text_response("DNS maps names to IPs.")
        return make_text_response("Example: example.com -> 93.184.216.34")

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("What is DNS?")
        await chat.run("slow timed out query")
        ans = await chat.run("Explain it with an example")

    assert "example.com" in ans
    assert all("slow" not in m["content"] for m in chat.messages)
    assert any("What is DNS?" in m["content"] for m in chat.messages)
