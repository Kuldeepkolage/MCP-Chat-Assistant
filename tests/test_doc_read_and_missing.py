from unittest.mock import AsyncMock, patch

from mcp.types import CallToolResult, TextContent, Tool
from ollama._types import ChatResponse, Message

from core.cli_chat import CliChat
from core.ollama_service import OllamaService


def _make_doc_client(docs: dict[str, str]):
    client = AsyncMock()
    client.list_tools.return_value = [
        Tool(
            name="read_doc_contents",
            description="Read doc",
            inputSchema={"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]},
        )
    ]

    async def read_resource(uri: str):
        if uri == "docs://documents":
            return list(docs.keys())
        return docs[uri.removeprefix("docs://documents/")]

    async def call_tool(name: str, args: dict):
        if name == "read_doc_contents":
            doc_id = args["doc_id"]
            if doc_id not in docs:
                return CallToolResult(content=[TextContent(type="text", text=f"Doc {doc_id} not found")], isError=True)
            return CallToolResult(content=[TextContent(type="text", text=docs[doc_id])], isError=False)
        return CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)

    client.read_resource.side_effect = read_resource
    client.call_tool.side_effect = call_tool
    return client


async def test_verbatim_read_returns_exact_text_with_zero_generations_and_caps_long_docs():
    docs = {
        "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
        "long.txt": "A" * 4500,
    }
    client = _make_doc_client(docs)
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    with patch("core.ollama_service.ollama.chat") as mock_chat:
        ans = await chat.run("Read deposition.md")
        long_ans = await chat.run("Show long.txt")

    mock_chat.assert_not_called()
    assert ans == "This deposition covers the testimony of Angela Smith, P.E."
    assert chat.last_turn_metrics["generations"] == 0
    assert chat.last_turn_metrics["route_reason"] == "verbatim_doc_read"
    assert "[truncated, 4500 characters total]" in long_ans
    assert chat.messages[-1]["content"] == long_ans


async def test_summarize_doc_stays_model_directed_and_sends_tool_result():
    docs = {"deposition.md": "This deposition covers the testimony of Angela Smith, P.E."}
    client = _make_doc_client(docs)
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    observed = []

    def fake_ollama(**kwargs):
        observed.append(list(kwargs["messages"]))
        if len(observed) == 1:
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="read_doc_contents",
                                arguments={"doc_id": "deposition.md"},
                            )
                        )
                    ],
                ),
            )
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="Covers Angela Smith, P.E."))

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        ans = await chat.run("Summarize deposition.md")

    assert len(observed) == 2
    assert any(m.get("role") == "tool" and "Angela Smith" in m.get("content", "") for m in observed[1])
    assert "Angela Smith" in ans


async def test_missing_at_file_and_imperative_read_return_deterministic_not_found_zero_gens():
    docs = {
        "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
        "plan.md": "The plan outlines implementation.",
    }
    client = _make_doc_client(docs)
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    with patch("core.ollama_service.ollama.chat") as mock_chat:
        ans1 = await chat.run("Tell me about @does_not_exist.md")
        ans2 = await chat.run("Read missing.txt")
        # Mixed message containing both real and missing @file
        ans3 = await chat.run("Compare @deposition.md and @missing2.md")

    mock_chat.assert_not_called()
    assert "does_not_exist.md" in ans1 and "Available documents: deposition.md, plan.md" in ans1
    assert "missing.txt" in ans2 and "Available documents: deposition.md, plan.md" in ans2
    assert "missing2.md" in ans3 and "Available documents: deposition.md, plan.md" in ans3
    assert chat.last_turn_metrics["generations"] == 0
    assert chat.last_turn_metrics["route_reason"] == "missing_doc"
    assert all("<context>" not in m.get("content", "") for m in chat.messages)
