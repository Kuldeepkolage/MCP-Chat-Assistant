import copy
import pytest

import mcp_server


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
