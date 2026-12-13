import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from core.chat import Chat
from core.ollama_service import OllamaService
from core.router import match_pure_doc_append, route_query
from mcp_client import MCPClient

SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "mcp_server.py")

PURE_APPEND_PHRASINGS = [
    'Add the line "Reviewed." to deposition.md',
    'add the line "Reviewed." to deposition.md',
    'Please add the line "Reviewed." to deposition.md.',
    'Can you add the line "Approved" to plan.md?',
    'Could you add a line "Checked" to spec.txt?',
    'Append the text "Note 1" to report.pdf',
    'Append a line "Final" in outlook.pdf',
    'Insert the line "Section A" into financials.docx',
    "Add the line 'Reviewed.' to deposition.md",
    "Append 'OK' to plan.md",
    "Insert 'Draft' in spec.txt",
    'Add "Footer" to report.pdf',
    'Add the text "Summary complete" to the file deposition.md',
    'Please append the line "Verified" to @plan.md',
    'Insert a line "End of doc" into the document spec.txt.',
]

COMPOUND_AND_OTHER_PHRASINGS = [
    'add the line "Verified." to deposition.md then Read deposition.md',
    'add the line "Reviewed" to deposition.md then Read deposition.md',
    'Add "A" to deposition.md and also add "B" to plan.md',
    'Append "X" to plan.md; read spec.txt',
    'Insert "Y" in report.pdf and then summarize it',
    'Add "Z" to deposition.md. Next, explain it.',
    'Change "implementation" to "deployment" in plan.md',
    'Replace "P.E." with "Ph.D." in deposition.md',
    'Delete the last line of deposition.md',
    'Remove "budget" from financials.docx',
    'Update spec.txt with new requirements',
    'Edit deposition.md to fix the typo',
    'Rewrite plan.md in bullet points',
    'Add a note about safety to deposition.md',
    'Add "X" to deposition.md after that show outlook.pdf',
]


def test_15_pure_append_and_15_compound_other_phrasings():
    assert len(PURE_APPEND_PHRASINGS) >= 15
    assert len(COMPOUND_AND_OTHER_PHRASINGS) >= 15
    docs = ["deposition.md", "report.pdf", "financials.docx", "outlook.pdf", "plan.md", "spec.txt"]

    for q in PURE_APPEND_PHRASINGS:
        parsed = match_pure_doc_append(q)
        assert parsed is not None, f"Expected pure append match: {q!r}"

    for q in COMPOUND_AND_OTHER_PHRASINGS:
        assert match_pure_doc_append(q) is None, f"Must NOT match pure append: {q!r}"
        decision = route_query(q, available_doc_ids=docs)
        assert decision.attach_tools is True
        assert decision.use_doc_tools is True


@pytest.mark.asyncio
async def test_safe_append_executes_with_zero_generations_and_preserves_original_text():
    async with MCPClient(command=sys.executable, args=[SERVER_SCRIPT]) as client:
        chat = Chat(llm_service=OllamaService("llama3.1"), clients={"doc_client": client})

        async def _list_docs():
            return ["deposition.md"]

        chat.list_docs_ids = _list_docs  # type: ignore[attr-defined]

        with patch("core.ollama_service.ollama.chat", side_effect=AssertionError("LLM must not be called")):
            reply = await chat.run('Add the line "Reviewed." to deposition.md')
            assert reply == "Added the line to deposition.md."
            assert chat.last_turn_metrics["generations"] == 0
            assert chat.last_turn_metrics["route_reason"] == "safe_doc_append"
            read_back = await chat.run("Read deposition.md")

        assert read_back == "This deposition covers the testimony of Angela Smith, P.E.\nReviewed."
