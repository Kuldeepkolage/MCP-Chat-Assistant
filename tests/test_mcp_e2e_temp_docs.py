import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from ollama._types import ChatResponse, Message

from core.cli_chat import CliChat
from core.ollama_service import OllamaService
from mcp_client import MCPClient

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = str(REPO_ROOT / "mcp_server.py")
REAL_DOCS_DIR = REPO_ROOT / "data" / "docs"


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


async def test_mcp_e2e_on_temp_docs_copy_read_edit_missing_invalid_args(tmp_path: Path):
    temp_docs = tmp_path / "docs"
    temp_docs.mkdir(parents=True, exist_ok=True)
    # Copy one real PDF into temp_docs so search_knowledge_base runs on a temp copy
    src_pdf = REAL_DOCS_DIR / "Videowaves_Campus_Brief_Engineering.pdf"
    if src_pdf.exists():
        shutil.copy2(src_pdf, temp_docs / src_pdf.name)
    (temp_docs / "temp_note.md").write_text("Temp note for testing.", encoding="utf-8")

    env = os.environ.copy()
    env["DOCS_DIR"] = str(temp_docs)

    fake_responses = [
        # 1. Read deposition.md via model-directed tool call
        make_tool_call_response("read_doc_contents", {"doc_id": "deposition.md"}),
        make_text_response("Read deposition.md."),
        # 2. Edit plan.md then read back
        make_tool_call_response(
            "edit_document",
            {"doc_id": "plan.md", "old_str": "implementation", "new_str": "verification"},
        ),
        make_tool_call_response("read_doc_contents", {"doc_id": "plan.md"}),
        make_text_response("Plan updated to verification."),
        # 3. Missing document
        make_tool_call_response("read_doc_contents", {"doc_id": "nonexistent.md"}),
        make_text_response("Handled missing document."),
        # 4. Invalid args (top_k=None) -> validation error, no crash
        make_tool_call_response("search_knowledge_base", {"query": "Videowaves", "top_k": None}),
        make_text_response("Handled invalid top_k."),
        # 5. Valid coerced top_k="2" -> searches temp copy of docs
        make_tool_call_response("search_knowledge_base", {"query": "Videowaves Video Engineer", "top_k": "2"}),
        make_text_response("Videowaves hires Video Engineers."),
    ]
    idx = 0

    def fake_ollama(**kwargs):
        nonlocal idx
        resp = fake_responses[idx]
        idx += 1
        return resp

    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT], env=env) as client:
        chat = CliChat(
            doc_client=client,
            clients={"doc_client": client},
            llm_service=OllamaService("llama3.1"),
        )
        with patch("core.ollama_service.ollama.chat", side_effect=fake_ollama):
            assert "deposition" in await chat.run("Read deposition.md using the tool")

            assert "verification" in await chat.run("Edit plan.md to change implementation to verification and read plan.md")
            assert any("verification" in m["content"] for m in chat.last_turn_tool_messages)

            assert "missing" in (await chat.run("Summarize nonexistent.md")).lower()
            assert any("Tool error:" in m["content"] for m in chat.last_turn_tool_messages)

            assert "invalid" in (await chat.run("Search my knowledge base for Videowaves")).lower()
            assert any("Invalid arguments" in m["content"] for m in chat.last_turn_tool_messages)

            assert "Video Engineers" in await chat.run("Search my knowledge base for Videowaves")
            kb_payload = json.loads(chat.last_turn_tool_messages[0]["content"])
            assert len(kb_payload) >= 1
            assert kb_payload[0]["source"] == "Videowaves_Campus_Brief_Engineering.pdf"
