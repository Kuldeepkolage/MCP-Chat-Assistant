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
    assert observed_systems[0] == observed_systems[2]
    assert observed_systems[1].startswith(TOOL_SYSTEM_PROMPT)


def test_router_phrasing_audit_52_queries():
    docs = ["deposition.md", "report.pdf", "financials.docx", "outlook.pdf", "plan.md", "spec.txt"]
    kb_yes = [
        "According to my knowledge base, explain Bayes theorem",
        "What do my notes say about diabetes?",
        "Check my PDFs for Videowaves openings",
        "From my documents, what is the probation period?",
        "Search the question bank for Markov Decision Process",
        "Summarize the deposition",
        "Look up MQTT vs COAP in my study files",
        "Search my knowledge base for Kundali calculators",
        "What does my resume say about Flutter?",
        "Check the loaded documents for bug MX-001",
        "Find in my docs what Napoleon Hill says about power",
        "In my notes, what is Master Mind?",
        "Does my knowledge base mention IEEE 802.15.4?",
        "Search the uploaded PDFs for cyclomatic complexity",
        "Read deposition.md",
        "Open report.pdf and tell me what it says",
        "Edit plan.md to replace implementation with rollout",
        "Update spec.txt with new requirements",
        "What is in financials.docx?",
        "Summarize outlook.pdf",
        "What is DNS, and also read deposition.md",
        "Check my files for Kukku Gift paper codes",
        "According to the documents, what is data refinery?",
        "Look in data/docs for software testing terms",
        "Search my PDFs for SRS requirements",
        "Can you check the question bank for taxonomy vs ontology?",
    ]
    kb_no = [
        "Hello",
        "How are you?",
        "Good morning!",
        "Thanks for the help",
        "What is TCP?",
        "What is DNS?",
        "Explain it with an example",
        "Why does that happen?",
        "What is the capital of Japan?",
        "How does HTTPS work?",
        "My laptop is slow, what should I check?",
        "My Python script throws a KeyError",
        "My Wi-Fi keeps disconnecting on Windows 11",
        "My friend asked me what REST APIs are",
        "My phone battery drains fast",
        "Compare Python lists and tuples",
        "Write a short poem about rain",
        "What is 15 percent of 200?",
        "How do I create a virtual environment in Python?",
        "Explain Bayes theorem in general",
        "How is the weather usually in Mumbai in July?",
        "What does my error message mean: ValueError?",
        "Help me debug my SQL query",
        "Tell me a quick fun fact",
        "Can you summarize what you just said?",
        "What is the difference between RAM and ROM?",
    ]

    for q in kb_yes:
        assert route_query(q, available_doc_ids=docs).attach_tools is True, f"KB miss: {q!r}"
    for q in kb_no:
        assert route_query(q, available_doc_ids=docs).attach_tools is False, f"Non-KB miss: {q!r}"


def test_router_heldout_32_queries():
    from evals.run_all import HELDOUT_KB_NO, HELDOUT_KB_YES, evaluate_router_set

    res = evaluate_router_set(HELDOUT_KB_YES, HELDOUT_KB_NO)
    assert res["total"] == 32
    assert res["accuracy"] == 1.0
    assert res["misses"] == []


async def test_tool_scoping_per_route():
    from mcp.types import TextContent, Tool

    observed_tool_names: list[list[str]] = []

    def fake_ollama(**kwargs):
        tools = kwargs.get("tools") or []
        observed_tool_names.append(sorted(t["function"]["name"] for t in tools))
        return ChatResponse(model="llama3.1", message=Message(role="assistant", content="OK"))

    client = AsyncMock()
    client.list_tools.return_value = [
        Tool(name="read_doc_contents", description="read", inputSchema={"type": "object", "properties": {}}),
        Tool(name="edit_document", description="edit", inputSchema={"type": "object", "properties": {}}),
        Tool(name="search_knowledge_base", description="search", inputSchema={"type": "object", "properties": {}}),
    ]
    client.call_tool.return_value = [TextContent(type="text", text="Deposition text.")]

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})
    # Give chat a list_docs_ids helper like CliChat
    async def _list_docs():
        return ["deposition.md"]
    chat.list_docs_ids = _list_docs  # type: ignore[attr-defined]

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        await chat.run("What does question 8 in my question bank ask?")
        await chat.run("Read deposition.md")
        await chat.run("Add a line to deposition.md")
        await chat.run("Search my knowledge base for Bayes and summarize deposition.md")

    # Turn 1 (KB): only search_knowledge_base
    # Turn 2 (Read deposition.md): verbatim 0 gens (no ollama call)
    # Turn 3 (Add a line to deposition.md): only read_doc_contents + edit_document
    # Turn 4 (Mixed KB + doc): all 3 tools
    assert observed_tool_names == [
        ["search_knowledge_base"],
        ["edit_document", "read_doc_contents"],
        ["edit_document", "read_doc_contents", "search_knowledge_base"],
    ]
