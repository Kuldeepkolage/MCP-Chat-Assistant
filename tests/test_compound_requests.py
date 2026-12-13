from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import TextContent, Tool
from ollama._types import ChatResponse, Message

from core.chat import Chat
from core.ollama_service import OllamaService
from core.router import match_imperative_doc_read, route_query

PURE_READ_PHRASINGS = [
    "Read deposition.md",
    "read deposition.md",
    "Please read deposition.md.",
    "Can you read deposition.md?",
    "Could you read deposition.md?",
    "Would you please read deposition.md",
    "Kindly read the file deposition.md",
    "Show deposition.md",
    "Show me deposition.md",
    "Show the document deposition.md",
    "Open report.pdf",
    "Please open the file report.pdf!",
    "Print financials.docx",
    "Display outlook.pdf",
    "Can you show me plan.md?",
    "Could you open spec.txt?",
    "Read @deposition.md",
    "Show me the doc plan.md.",
    "Open the document outlook.pdf",
    "Display spec.txt please.",
]

COMPOUND_AND_EDIT_PHRASINGS = [
    'add the line "Reviewed" to deposition.md then Read deposition.md',
    "Add 'Reviewed' to deposition.md",
    "Append a note to plan.md",
    "Insert a header into spec.txt",
    "Write a summary into report.pdf",
    "Change 'budget' to 'forecast' in financials.docx",
    "Replace 'step 1' with 'phase 1' in plan.md",
    "Delete the last line of deposition.md",
    "Remove the old sentence from spec.txt",
    "Update outlook.pdf with new numbers",
    "Edit deposition.md",
    "Rename section 1 in plan.md",
    "Read deposition.md and report.pdf",
    "Show deposition.md then explain what it means",
    "Open plan.md; read spec.txt",
    "Read deposition.md, also summarize it",
    "Open report.pdf and then check financials.docx",
    "Read deposition.md. Next, tell me who Angela Smith is.",
    "Show plan.md, after that update it",
    "Read deposition.md and answer what her title is",
]


def test_20_pure_read_phrasings_match_verbatim_shortcut():
    assert len(PURE_READ_PHRASINGS) >= 20
    for q in PURE_READ_PHRASINGS:
        assert match_imperative_doc_read(q) is not None, f"Expected pure read match for: {q!r}"


def test_20_compound_and_edit_phrasings_bypass_verbatim_and_route_to_doc_tools():
    assert len(COMPOUND_AND_EDIT_PHRASINGS) >= 20
    docs = ["deposition.md", "report.pdf", "financials.docx", "outlook.pdf", "plan.md", "spec.txt"]
    for q in COMPOUND_AND_EDIT_PHRASINGS:
        assert match_imperative_doc_read(q) is None, f"Compound/edit must NOT trigger verbatim shortcut: {q!r}"
        decision = route_query(q, available_doc_ids=docs)
        assert decision.attach_tools is True, f"Expected tools attached for: {q!r}"
        assert decision.use_doc_tools is True, f"Expected doc tools for: {q!r}"


@pytest.mark.asyncio
async def test_compound_edit_then_read_reaches_model_with_edit_document_attached():
    observed_tools: list[list[str]] = []
    call_count = 0

    def fake_ollama(**kwargs):
        nonlocal call_count
        call_count += 1
        tools = kwargs.get("tools") or []
        observed_tools.append(sorted(t["function"]["name"] for t in tools))
        if call_count == 1:
            return ChatResponse(
                model="llama3.1",
                message=Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="edit_document",
                                arguments={"doc_id": "deposition.md", "old_str": "P.E.", "new_str": "P.E. Reviewed"},
                            )
                        ),
                        Message.ToolCall(
                            function=Message.ToolCall.Function(
                                name="read_doc_contents",
                                arguments={"doc_id": "deposition.md"},
                            )
                        ),
                    ],
                ),
            )
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="Updated deposition.md with Reviewed."),
        )

    client = AsyncMock()
    client.list_tools.return_value = [
        Tool(name="read_doc_contents", description="read", inputSchema={"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}),
        Tool(name="edit_document", description="edit", inputSchema={"type": "object", "properties": {"doc_id": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}}, "required": ["doc_id", "old_str", "new_str"]}),
        Tool(name="search_knowledge_base", description="search", inputSchema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}),
    ]
    client.call_tool.side_effect = [
        [TextContent(type="text", text="Edited")],
        [TextContent(type="text", text="This deposition covers the testimony of Angela Smith, P.E. Reviewed")],
    ]

    chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})

    async def _list_docs():
        return ["deposition.md"]

    chat.list_docs_ids = _list_docs  # type: ignore[attr-defined]

    with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
        reply = await chat.run('add the line "Reviewed" to deposition.md then Read deposition.md')

    assert "Updated deposition.md" in reply
    assert chat.last_turn_metrics["generations"] == 2
    assert chat.last_turn_metrics["route_reason"] == "doc_intent"
    assert "edit_document" in observed_tools[0]
    assert "read_doc_contents" in observed_tools[0]
    assert "search_knowledge_base" not in observed_tools[0]
    assert client.call_tool.call_count == 2
