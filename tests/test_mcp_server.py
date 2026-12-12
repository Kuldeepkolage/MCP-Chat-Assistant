import copy
import json
import sys
from pathlib import Path
import pytest

import mcp_server
from mcp_client import MCPClient


@pytest.fixture(autouse=True)
def restore_docs():
    snapshot = copy.deepcopy(mcp_server.docs)
    yield
    mcp_server.docs.clear()
    mcp_server.docs.update(snapshot)


def test_read_doc_contents_success():
    content = mcp_server.read_document("deposition.md")
    assert "Angela Smith" in content


def test_read_doc_contents_missing_raises():
    with pytest.raises(ValueError, match="not found"):
        mcp_server.read_document("nonexistent.md")


def test_edit_document_success():
    mcp_server.edit_document("plan.md", "implementation", "rollout")
    assert "rollout" in mcp_server.docs["plan.md"]
    assert "implementation" not in mcp_server.docs["plan.md"]


def test_edit_document_missing_raises():
    with pytest.raises(ValueError, match="not found"):
        mcp_server.edit_document("missing.md", "a", "b")


def test_list_docs_resource():
    doc_ids = mcp_server.list_docs()
    assert isinstance(doc_ids, list)
    assert "deposition.md" in doc_ids
    assert "plan.md" in doc_ids


def test_fetch_doc_resource_success():
    assert "condenser tower" in mcp_server.fetch_doc("report.pdf")


def test_fetch_doc_resource_missing_raises():
    with pytest.raises(ValueError, match="not found"):
        mcp_server.fetch_doc("unknown.txt")


def test_format_prompt():
    messages = mcp_server.format_document("deposition.md")
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert "deposition.md" in messages[0].content.text
    assert "edit_document" in messages[0].content.text


def test_summarize_prompt():
    messages = mcp_server.summarize_document("deposition.md")
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert "deposition.md" in messages[0].content.text
    assert "read_doc_contents" in messages[0].content.text


def test_search_knowledge_base_returns_ranked_chunks_with_sources(tmp_path: Path, monkeypatch):
    (tmp_path / "guide.md").write_text(
        "MCP tools let local Ollama models search documents accurately.",
        encoding="utf-8",
    )
    (tmp_path / "other.txt").write_text(
        "Unrelated gardening notes about watering tomatoes in summer.",
        encoding="utf-8",
    )
    monkeypatch.setattr(mcp_server, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(mcp_server, "_retriever", None)

    raw = mcp_server.search_knowledge_base("Ollama tools search documents", top_k=2)
    results = json.loads(raw)

    assert len(results) == 2
    assert results[0]["source"] == "guide.md"
    assert "Ollama" in results[0]["text"]
    assert "score" in results[0]


async def test_mcp_client_lists_and_calls_search_knowledge_base():
    server_script = str(Path(__file__).resolve().parent.parent / "mcp_server.py")
    async with MCPClient(command=sys.executable, args=[server_script]) as client:
        tools = await client.list_tools()
        tool_names = [t.name for t in tools]
        assert "search_knowledge_base" in tool_names

        res = await client.call_tool(
            "search_knowledge_base",
            {"query": "Videowaves Video Engineers", "top_k": 2},
        )
        assert not res.isError
        items = json.loads(res.content[0].text)
        assert len(items) >= 1
        assert items[0]["source"] == "Videowaves_Campus_Brief_Engineering.pdf"
