import copy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import mcp_server
from core.tools import ToolManager
from mcp_client import MCPClient

SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "mcp_server.py")


def test_mcp_server_edit_document_rejects_empty_missing_and_ambiguous_old_str():
    with patch.dict(
        mcp_server.docs,
        copy.deepcopy(
            {
                "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
                "dup.md": "line one\nline one\n",
            }
        ),
        clear=True,
    ):
        original = mcp_server.docs["deposition.md"]

        # Exact failing call from live run: old_str=""
        with pytest.raises(ValueError, match="old_str is empty"):
            mcp_server.edit_document(doc_id="deposition.md", old_str="", new_str="Reviewed.")
        assert mcp_server.docs["deposition.md"] == original

        # Whitespace-only old_str
        with pytest.raises(ValueError, match="old_str is empty"):
            mcp_server.edit_document(doc_id="deposition.md", old_str="   \n", new_str="Reviewed.")
        assert mcp_server.docs["deposition.md"] == original

        # Not found
        with pytest.raises(ValueError, match="old_str not found"):
            mcp_server.edit_document(doc_id="deposition.md", old_str="nonexistent snippet", new_str="Reviewed.")
        assert mcp_server.docs["deposition.md"] == original

        # Ambiguous (> 1 occurrence)
        dup_original = mcp_server.docs["dup.md"]
        with pytest.raises(ValueError, match="old_str found 2 times"):
            mcp_server.edit_document(doc_id="dup.md", old_str="line one", new_str="line two")
        assert mcp_server.docs["dup.md"] == dup_original

        # Successful unique replacement + read-after-edit
        mcp_server.edit_document(
            doc_id="deposition.md",
            old_str="Angela Smith, P.E.",
            new_str="Angela Smith, P.E.\nReviewed.",
        )
        assert mcp_server.read_document("deposition.md") == (
            "This deposition covers the testimony of Angela Smith, P.E.\nReviewed."
        )


@pytest.mark.asyncio
async def test_tool_layer_blocks_empty_old_str_and_surfaces_retry_hint():
    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        msgs = await ToolManager.execute_tool_requests(
            {"doc_client": client},
            response=None,
            tool_calls_override=[
                {
                    "function": {
                        "name": "edit_document",
                        "arguments": {"doc_id": "deposition.md", "old_str": "", "new_str": "Reviewed."},
                    }
                }
            ],
        )
        assert len(msgs) == 1
        assert "old_str is empty" in msgs[0]["content"]
        assert "read_doc_contents" in msgs[0]["content"]

        # Verify document in MCP server remained byte-identical
        read_msgs = await ToolManager.execute_tool_requests(
            {"doc_client": client},
            response=None,
            tool_calls_override=[
                {"function": {"name": "read_doc_contents", "arguments": {"doc_id": "deposition.md"}}}
            ],
        )
        assert read_msgs[0]["content"] == "This deposition covers the testimony of Angela Smith, P.E."


@pytest.mark.asyncio
async def test_honest_edit_result_overrides_false_success_claim_from_model():
    from ollama._types import ChatResponse, Message

    from core.chat import Chat
    from core.ollama_service import OllamaService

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
                                name="edit_document",
                                arguments={"doc_id": "deposition.md", "old_str": "", "new_str": "Reviewed."},
                            )
                        )
                    ],
                ),
            )
        # Lying 8B model claims success despite tool error!
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content='The line "Reviewed." has been added to deposition.md.'),
        )

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})

        async def _list_docs():
            return ["deposition.md"]

        chat.list_docs_ids = _list_docs  # type: ignore[attr-defined]

        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
            reply = await chat.run('Change "" to "Reviewed." in deposition.md')

    assert reply.startswith("Edit failed:")
    assert "The document was not changed." in reply
    assert "has been added" not in reply


@pytest.mark.asyncio
async def test_honest_edit_result_confirms_doc_id_when_model_omits_it():
    from ollama._types import ChatResponse, Message

    from core.chat import Chat
    from core.ollama_service import OllamaService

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
                                name="edit_document",
                                arguments={"doc_id": "deposition.md", "old_str": "P.E.", "new_str": "P.E.\nReviewed."},
                            )
                        )
                    ],
                ),
            )
        return ChatResponse(
            model="llama3.1",
            message=Message(role="assistant", content="Done!"),
        )

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})

        async def _list_docs():
            return ["deposition.md"]

        chat.list_docs_ids = _list_docs  # type: ignore[attr-defined]

        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
            reply = await chat.run('Update P.E. in deposition.md')

    assert "deposition.md" in reply
    assert reply.startswith("Confirmed edit to deposition.md.")
