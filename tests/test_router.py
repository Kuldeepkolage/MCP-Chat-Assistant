from unittest.mock import AsyncMock, patch

from ollama._types import ChatResponse, Message

from core.chat import Chat, DEFAULT_SYSTEM_PROMPT, TOOL_SYSTEM_PROMPT
from core.cli_chat import CliChat
from core.ollama_service import OllamaService
from core.router import route_query
from core.tools import ToolManager


def test_router_no_tools_for_greetings_general_and_followups():
    for q in [
        "Hello",
        "How are you?",
        "What is TCP?",
        "What is DNS?",
        "Explain it with an example",
        "What is the capital of Japan?",
    ]:
        decision = route_query(q, available_doc_ids=["deposition.md", "plan.md"])
        assert decision.attach_tools is False, f"Expected no tools for {q!r}"


def test_router_attaches_tools_for_kb_doc_and_mixed_requests():
    for q in [
        "According to my knowledge base, explain Bayes' theorem",
        "Search my documents for diabetes detection",
        "Read deposition.md",
        "What is DNS, and also read deposition.md",
        "Edit plan.md to change implementation to rollout",
    ]:
        decision = route_query(q, available_doc_ids=["deposition.md", "plan.md"])
        assert decision.attach_tools is True, f"Expected tools for {q!r}"


def test_router_skips_tools_when_only_injected_at_file_is_referenced():
    decision = route_query(
        "Tell me about @deposition.md",
        available_doc_ids=["deposition.md", "plan.md"],
        injected_docs={"deposition.md"},
    )
    assert decision.attach_tools is False
    assert decision.reason == "injected_at_file_only"


def test_router_keeps_tools_for_mixed_injected_at_file_and_kb_query():
    decision = route_query(
        "Tell me about @deposition.md and search my knowledge base for diabetes",
        available_doc_ids=["deposition.md", "plan.md"],
        injected_docs={"deposition.md"},
    )
    assert decision.attach_tools is True


async def test_chat_sends_none_tools_on_direct_turn_and_single_generation():
    captured_tools = []

    def fake_ollama_chat(**kwargs):
        captured_tools.append(kwargs.get("tools"))
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="DNS translates domain names to IP addresses."),
        )

    mock_client = AsyncMock()
    mock_client.list_tools.return_value = []
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": mock_client})

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
        ans = await chat.run("What is DNS?")

    assert "DNS" in ans
    assert captured_tools == [None]


async def test_clichat_blocks_duplicate_read_for_already_injected_at_file():
    doc_client = AsyncMock()
    doc_client.list_tools.return_value = []

    async def read_resource(uri: str):
        if uri == "docs://documents":
            return ["deposition.md", "plan.md"]
        return "This deposition covers the testimony of Angela Smith, P.E."

    doc_client.read_resource.side_effect = read_resource

    captured_tools = []

    def fake_ollama_chat(**kwargs):
        captured_tools.append(kwargs.get("tools"))
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="The deposition covers Angela Smith, P.E."),
        )

    chat = CliChat(
        doc_client=doc_client,
        clients={"doc_client": doc_client},
        llm_service=OllamaService("llama3.1"),
    )
    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama_chat):
        ans = await chat.run("Tell me about @deposition.md")

    assert "Angela Smith" in ans
    assert captured_tools == [None]

    # Even if execute_tool_requests is invoked with blocked_read_docs, read_doc_contents is blocked
    from mcp.types import Tool

    doc_client.list_tools.return_value = [
        Tool(
            name="read_doc_contents",
            description="Read doc",
            inputSchema={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        )
    ]
    fake_tc = ChatResponse(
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
    msgs = await ToolManager.execute_tool_requests(
        {"doc_client": doc_client},
        fake_tc,
        blocked_read_docs={"deposition.md"},
    )
    assert len(msgs) == 1
    assert "already provided in the conversation context" in msgs[0]["content"]
    doc_client.call_tool.assert_not_called()


def test_chat_trim_history_preserves_user_boundary():
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={}, max_history_messages=4)
    chat.messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "tool_name": "t", "content": "r1"},
        {"role": "assistant", "content": "a1b"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    chat._trim_history()
    assert chat.messages[0]["role"] == "user"
    assert chat.messages == [
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]


async def test_system_prompt_prefix_is_stable_across_direct_and_tool_turns():
    assert TOOL_SYSTEM_PROMPT.startswith(DEFAULT_SYSTEM_PROMPT)

    observed_systems = []

    def fake_ollama(**kwargs):
        observed_systems.append(kwargs["messages"][0]["content"])
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="OK"))

    client = AsyncMock()
    client.list_tools.return_value = []
    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("Hello")
        await chat.run("According to my knowledge base, explain Bayes")
        await chat.run("What is DNS?")

    assert len(observed_systems) == 3
    assert all(s.startswith(DEFAULT_SYSTEM_PROMPT) for s in observed_systems)
    assert observed_systems[0] == DEFAULT_SYSTEM_PROMPT
    assert observed_systems[1] == TOOL_SYSTEM_PROMPT
    assert observed_systems[2] == DEFAULT_SYSTEM_PROMPT
