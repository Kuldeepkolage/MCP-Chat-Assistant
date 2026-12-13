import sys
from pathlib import Path
from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.chat import Chat, DEFAULT_SYSTEM_PROMPT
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


async def test_chat_executes_real_captured_json_in_content_tool_call():
    """Replay the real raw Case A llama3.1 response that embedded JSON in content."""
    raw_captured_content = (
        'To answer the user\'s question, we need to understand the query and extract relevant '
        'information. The query is "Hello, who are you?" which is a general greeting.\n\n'
        'Here is the function call with its proper arguments:\n\n'
        '{"name": "search_knowledge_base", "parameters": {"query": "Hello, who are you?", "top_k": 1}}'
    )
    fake_responses = [
        ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content=raw_captured_content),
        ),
        make_text_response("Hello! I am an assistant connected to your documents."),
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
            answer = await chat.run("Hello, who are you?")

    assert call_idx == 2
    assert answer == "Hello! I am an assistant connected to your documents."
    tool_msgs = [m for m in chat.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_name"] == "search_knowledge_base"


async def test_json_in_content_rejects_unknown_tool_and_invalid_schema():
    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        tools = await ToolManager.get_all_tools({"doc_client": client})

    # Unknown tool name must never be detected/executed
    unknown_json = '{"name": "delete_everything", "parameters": {"path": "/"}}'
    assert ToolManager.extract_tool_calls_from_content(unknown_json, tools) == []

    # Known tool name with invalid schema (missing required query / wrong type) must be rejected
    bad_schema_json = '{"name": "search_knowledge_base", "parameters": {"top_k": "bad"}}'
    assert ToolManager.extract_tool_calls_from_content(bad_schema_json, tools) == []

    # Real Case B type mismatch: string '1' for integer top_k is rejected by strict schema check
    bad_type_json = '{"name": "search_knowledge_base", "parameters": {"query": "test", "top_k": "1"}}'
    assert ToolManager.extract_tool_calls_from_content(bad_type_json, tools) == []


async def test_chat_passes_system_prompt_and_tool_descriptions_are_scoped():
    captured_kwargs = {}

    def fake_ollama_chat(**kwargs):
        captured_kwargs.update(kwargs)
        return make_text_response("Hello! I am your local AI assistant.")

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        tools = await ToolManager.get_all_tools({"doc_client": client})
        kb_tool = next(t for t in tools if t["function"]["name"] == "search_knowledge_base")
        assert "do not use for greetings" in kb_tool["function"]["description"].lower()

        llm = OllamaService(model="llama3.1")
        chat = Chat(llm_service=llm, clients={"doc_client": client})
        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
            answer = await chat.run("Hello, who are you?")

    assert answer == "Hello! I am your local AI assistant."
    assert captured_kwargs["messages"][0]["role"] == "system"
    assert captured_kwargs["messages"][0]["content"] == DEFAULT_SYSTEM_PROMPT


async def test_chat_stops_at_max_tool_iterations_with_clear_message():
    def always_tool_call(**kwargs):
        return make_tool_call_response("read_doc_contents", {"doc_id": "deposition.md"})

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        llm = OllamaService(model="llama3.1")
        chat = Chat(llm_service=llm, clients={"doc_client": client}, max_iterations=2)
        with patch("core.ollama_service.ollama.chat", side_effect=always_tool_call):
            answer = await chat.run("Read deposition.md")

    assert "maximum of 2 tool-calling iterations" in answer


async def test_chat_returns_clear_message_on_request_timeout():
    import time

    def slow_ollama_chat(**kwargs):
        time.sleep(0.25)
        return make_text_response("too late")

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        llm = OllamaService(model="llama3.1")
        chat = Chat(llm_service=llm, clients={"doc_client": client}, request_timeout=0.05)
        with patch("core.ollama_service.ollama.chat", side_effect=slow_ollama_chat):
            answer = await chat.run("Hello")

    assert "timed out" in answer.lower()
    assert "llama3.1" in answer



