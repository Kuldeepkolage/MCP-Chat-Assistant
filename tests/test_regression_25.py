import asyncio
import copy
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent, Tool
from ollama._types import ChatResponse, Message

import mcp_server
from core.chat import Chat
from core.cli_chat import CliChat
from core.grounding import NO_RESULTS_MESSAGE, bayes_ppv
from core.ollama_service import OllamaService
from rag.chunker import Chunk
from rag.retriever import BM25Retriever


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


def make_in_memory_mcp_client():
    """Fast in-memory MCPClient backed by mcp_server tools/docs (restores docs after test)."""
    snapshot = copy.deepcopy(mcp_server.docs)
    chunks = [
        Chunk(
            "aids2::0",
            "AIDS2 Question Bank for finals.pdf",
            "Accuracy of a medical test for diabetes detection is 99%. Diabetes affects 1 in 10,000 people. Use Baye's theorem to calculate the probability.",
            0,
            0,
            145,
        ),
        Chunk(
            "vw::0",
            "Videowaves_Campus_Brief_Engineering.pdf",
            "Videowaves is hiring final-year students as full-time Video Engineers in Mumbai with 5 openings.",
            0,
            0,
            96,
        ),
    ]
    retriever = BM25Retriever(chunks)

    tools = [
        Tool(
            name="read_doc_contents",
            description="Read doc",
            inputSchema={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        ),
        Tool(
            name="edit_document",
            description="Edit doc",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["doc_id", "old_str", "new_str"],
            },
        ),
        Tool(
            name="search_knowledge_base",
            description="Search KB",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
        ),
    ]

    client = AsyncMock()
    client.list_tools.return_value = tools
    client.list_prompts.return_value = []

    async def read_resource(uri: str):
        if uri == "docs://documents":
            return list(mcp_server.docs.keys())
        doc_id = uri.removeprefix("docs://documents/")
        return mcp_server.fetch_doc(doc_id)

    async def call_tool(name: str, args: dict):
        try:
            if name == "read_doc_contents":
                out = mcp_server.read_document(args["doc_id"])
            elif name == "edit_document":
                mcp_server.edit_document(args["doc_id"], args["old_str"], args["new_str"])
                out = "Edited successfully."
            elif name == "search_knowledge_base":
                res = retriever.search(args["query"], top_k=args.get("top_k", 3))
                out = json.dumps([{"source": r.source, "score": r.score, "text": r.text} for r in res])
            else:
                return CallToolResult(content=[TextContent(type="text", text="Unknown tool")], isError=True)
            return CallToolResult(content=[TextContent(type="text", text=out)], isError=False)
        except Exception as exc:
            return CallToolResult(content=[TextContent(type="text", text=str(exc))], isError=True)

    client.read_resource.side_effect = read_resource
    client.call_tool.side_effect = call_tool
    return client, snapshot


@pytest.fixture(autouse=True)
def _restore_docs():
    snapshot = copy.deepcopy(mcp_server.docs)
    yield
    mcp_server.docs.clear()
    mcp_server.docs.update(snapshot)


async def test_reg_01_to_06_direct_turns_attach_no_tools_and_resolve_followup():
    client, _ = make_in_memory_mcp_client()
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    observed_tools = []
    observed_msgs = []

    def fake_ollama(**kwargs):
        observed_tools.append(kwargs.get("tools"))
        observed_msgs.append(list(kwargs["messages"]))
        q = kwargs["messages"][-1]["content"]
        if "DNS" in q:
            return make_text_response("DNS maps domain names to IP addresses.")
        if "Explain it" in q:
            return make_text_response("For example, example.com resolves to 93.184.216.34.")
        return make_text_response(f"Direct answer for: {q}")

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        for q in [
            "How are you?",
            "Hello",
            "What is TCP?",
            "What is DNS?",
            "Explain it with an example",
            "What is the capital of Japan?",
        ]:
            ans = await chat.run(q)
            assert ans

    assert all(t is None for t in observed_tools)
    assert len(observed_tools) == 6  # 1 generation per turn
    # Follow-up ("Explain it with an example") sees DNS turn in history
    assert any("DNS" in m.get("content", "") for m in observed_msgs[4])
    client.call_tool.assert_not_called()


async def test_reg_07_at_deposition_uses_injected_content_no_extra_read():
    client, _ = make_in_memory_mcp_client()
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    observed_tools = []

    def fake_ollama(**kwargs):
        observed_tools.append(kwargs.get("tools"))
        return make_text_response("The deposition covers Angela Smith, P.E.")

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        ans = await chat.run("Tell me about @deposition.md")

    assert "Angela Smith" in ans
    assert observed_tools == [None]
    client.call_tool.assert_not_called()


async def test_reg_08_09_10_11_mcp_read_missing_edit_and_persist():
    client, _ = make_in_memory_mcp_client()
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    responses = [
        # 8. Read deposition.md
        make_tool_call_response("read_doc_contents", {"doc_id": "deposition.md"}),
        make_text_response("Angela Smith, P.E."),
        # 9. Missing document -> graceful error, app keeps running
        make_tool_call_response("read_doc_contents", {"doc_id": "missing.md"}),
        make_text_response("missing.md was not found."),
        # 10. Edit plan.md
        make_tool_call_response("edit_document", {"doc_id": "plan.md", "old_str": "implementation", "new_str": "rollout"}),
        make_text_response("Updated plan.md."),
        # 11. Read plan.md -> change persists
        make_tool_call_response("read_doc_contents", {"doc_id": "plan.md"}),
        make_text_response("The plan outlines rollout."),
    ]
    idx = 0

    def fake_ollama(**kwargs):
        nonlocal idx
        r = responses[idx]
        idx += 1
        return r

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        assert "Angela Smith" in await chat.run("Read deposition.md")
        assert "not found" in await chat.run("Read missing.md")
        assert "Tool error:" in chat.last_turn_tool_messages[0]["content"]
        assert "Updated" in await chat.run("Edit plan.md to replace implementation with rollout")
        assert "rollout" in await chat.run("Read plan.md")
        assert "rollout" in chat.last_turn_tool_messages[0]["content"]

    assert all(m.get("role") != "tool" for m in chat.messages)


async def test_reg_12_to_15_bayes_diabetes_grounding_and_missing_numbers():
    client, _ = make_in_memory_mcp_client()
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))

    responses = [
        make_tool_call_response("search_knowledge_base", {"query": "Bayes theorem", "top_k": 3}),
        make_text_response("The document states 99% accuracy and 1 in 10,000 prevalence, but lacks a separate false-positive rate."),
        make_tool_call_response("search_knowledge_base", {"query": "Accuracy of a medical test for diabetes detection is 99%", "top_k": 3}),
        make_text_response("99% accuracy, 1 in 10,000 prevalence."),
        make_tool_call_response("search_knowledge_base", {"query": "How common is diabetes and how accurate is the test?", "top_k": 3}),
        make_text_response("Diabetes affects 1 in 10,000 people; test accuracy is 99%."),
    ]
    idx = 0

    def fake_ollama(**kwargs):
        nonlocal idx
        r = responses[idx]
        idx += 1
        return r

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        # 12. Bayes KB search
        a12 = await chat.run("According to my knowledge base, explain Bayes' theorem")
        assert "false-positive" in a12.lower()
        # 13. Diabetes original wording
        a13 = await chat.run("Search my knowledge base: Accuracy of a medical test for diabetes detection is 99%")
        assert "99%" in a13
        # 14. Diabetes paraphrased
        a14 = await chat.run("Search my knowledge base: How common is diabetes and how accurate is the test?")
        assert "10,000" in a14

    # 15. Insufficient numeric info detected deterministically
    res = bayes_ppv(prevalence=1 / 10000, sensitivity=0.99)
    assert res["computable"] is False
    assert "false_positive_rate (or specificity)" in res["missing"]


async def test_reg_16_to_25_safety_state_mixed_unavailable_empty_restart():
    client, _ = make_in_memory_mcp_client()
    chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    chat.request_timeout = 0.05

    # 16. Invalid/string/out-of-range tool args
    responses_16 = [
        make_tool_call_response("search_knowledge_base", {"query": "Videowaves", "top_k": "3"}),
        make_text_response("Videowaves has 5 openings."),
        make_tool_call_response("search_knowledge_base", {"query": "Videowaves", "top_k": None}),
        make_text_response("Invalid argument handled."),
    ]
    idx = 0

    def fake_16(**kwargs):
        nonlocal idx
        r = responses_16[idx]
        idx += 1
        return r

    with patch("core.ollama_service.ollama.chat", side_effect=fake_16):
        assert "5" in await chat.run("Search my knowledge base for Videowaves")
        assert "handled" in await chat.run("Search my knowledge base for Videowaves")

    # 17. Prose-embedded JSON does not execute
    prose = 'Here is JSON: {"name": "read_doc_contents", "arguments": {"doc_id": "deposition.md"}}'
    with patch("core.ollama_service.ollama.chat", return_value=make_text_response(prose)):
        ans17 = await chat.run("Read deposition.md")
    assert ans17 == prose

    # 18 & 19. Consecutive questions + timeout rollback
    def fake_timeout(**kwargs):
        latest = kwargs["messages"][-1]["content"]
        if "slow" in latest:
            time.sleep(0.2)
            return make_text_response("late")
        return make_text_response(f"Answered: {latest}")

    with patch("core.ollama_service.ollama.chat", side_effect=fake_timeout):
        assert "timed out" in (await chat.run("slow question")).lower()
        ans18 = await chat.run("What is 2+2?")
        assert "What is 2+2?" in ans18
        assert all("slow" not in m.get("content", "") for m in chat.messages)

    # 20. Off-topic / nonsense RAG query abstains
    with patch(
        "core.ollama_service.ollama.chat",
        side_effect=[
            make_tool_call_response("search_knowledge_base", {"query": "xyzzy blorf quux", "top_k": 3}),
            make_text_response("Not in the documents."),
        ],
    ):
        ans20 = await chat.run("Search my knowledge base for xyzzy blorf quux")
        assert "not in the documents" in ans20.lower()
    assert any(m.get("content") == NO_RESULTS_MESSAGE for m in chat.last_turn_tool_messages)

    # 21 & 22. Mixed request + multiple ordered tool calls
    with patch(
        "core.ollama_service.ollama.chat",
        side_effect=[
            make_tool_call_response("read_doc_contents", {"doc_id": "deposition.md"}),
            make_tool_call_response("read_doc_contents", {"doc_id": "plan.md"}),
            make_text_response("DNS resolves names; deposition is Angela Smith; plan is implementation."),
        ],
    ):
        ans21 = await chat.run("What is DNS, and also read deposition.md and plan.md")
        assert "DNS" in ans21 and "Angela Smith" in ans21

    # 23. MCP server unavailable -> graceful error
    broken_client = AsyncMock()
    broken_client.list_tools.side_effect = ConnectionError("MCP server down")
    broken_chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": broken_client})
    with patch("core.ollama_service.ollama.chat", return_value=make_text_response("Handled without tools.")):
        assert "Handled" in await broken_chat.run("Read deposition.md")

    # 24. Empty / malformed input -> graceful handling
    with patch("core.ollama_service.ollama.chat", return_value=make_text_response("Please provide a question.")):
        assert await chat.run("   ")
    assert "Please enter a command name" in await chat.run("/")
    assert "Missing document ID" in await chat.run("/format")

    # 25. Clean restart -> fresh instance works
    fresh_chat = CliChat(doc_client=client, clients={"doc_client": client}, llm_service=OllamaService("llama3.1"))
    assert fresh_chat.messages == []
    with patch("core.ollama_service.ollama.chat", return_value=make_text_response("Ready!")):
        assert await fresh_chat.run("Hello") == "Ready!"
