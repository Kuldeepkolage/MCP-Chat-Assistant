import sys
from pathlib import Path
from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.chat import Chat
from core.ollama_service import OllamaService
from core.tools import ToolManager
from mcp_client import MCPClient

SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "mcp_server.py")


def make_tool_call_response(name: str, arguments: dict) -> ChatResponse:
    return ChatResponse(
        model="llama3.1",
        message=Message(
            role="assistant",
            content="",
            tool_calls=[
                Message.ToolCall(
                    function=Message.ToolCall.Function(
                        name=name,
                        arguments=arguments,
                    )
                )
            ],
        ),
    )


def make_text_response(text: str) -> ChatResponse:
    return ChatResponse(
        model="llama3.1",
        message=Message(role="assistant", content=text),
    )


async def test_tool_manager_formats_mcp_tools_for_ollama():
    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        tools = await ToolManager.get_all_tools({"doc_client": client})

    names = {t["function"]["name"] for t in tools}
    assert names == {"read_doc_contents", "edit_document", "search_knowledge_base"}
    for tool in tools:
        assert tool["type"] == "function"
        assert "description" in tool["function"]
        assert tool["function"]["parameters"]["type"] == "object"


async def test_chat_loop_executes_mocked_ollama_tool_call_via_mcp_client():
    observed_calls = []

    fake_responses = [
        make_tool_call_response("read_doc_contents", {"doc_id": "deposition.md"}),
        make_text_response("The deposition covers Angela Smith, P.E."),
    ]

    def fake_ollama_chat(**kwargs):
        observed_calls.append(
            {
                "model": kwargs["model"],
                "messages": list(kwargs["messages"]),
                "tools": kwargs.get("tools"),
            }
        )
        return fake_responses[len(observed_calls) - 1]

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        llm = OllamaService(model="llama3.1")
        chat = Chat(llm_service=llm, clients={"doc_client": client})

        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
            answer = await chat.run("Read deposition.md using the tool")

    assert answer == "The deposition covers Angela Smith, P.E."
    assert len(observed_calls) == 2

    # First call receives MCP tools in Ollama format
    first_call_tool_names = {t["function"]["name"] for t in observed_calls[0]["tools"]}
    assert first_call_tool_names == {"read_doc_contents", "edit_document", "search_knowledge_base"}

    # Second call receives the tool result produced by the real MCP server
    second_call_messages = observed_calls[1]["messages"]
    tool_msgs = [m for m in second_call_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_name"] == "read_doc_contents"
    assert "Angela Smith" in tool_msgs[0]["content"]


async def test_chat_loop_executes_edit_then_read_via_mcp_client():
    fake_responses = [
        make_tool_call_response(
            "edit_document",
            {"doc_id": "plan.md", "old_str": "implementation", "new_str": "deployment"},
        ),
        make_tool_call_response("read_doc_contents", {"doc_id": "plan.md"}),
        make_text_response("Updated plan.md to mention deployment."),
    ]
    call_idx = 0

    def fake_ollama_chat(**kwargs):
        nonlocal call_idx
        resp = fake_responses[call_idx]
        call_idx += 1
        return resp

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        llm = OllamaService(model="llama3.1")
        chat = Chat(llm_service=llm, clients={"doc_client": client})

        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
            answer = await chat.run("In plan.md replace implementation with deployment")

    assert answer == "Updated plan.md to mention deployment."
    assert call_idx == 3
    tool_msgs = [m for m in chat.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    assert "deployment" in tool_msgs[1]["content"]
