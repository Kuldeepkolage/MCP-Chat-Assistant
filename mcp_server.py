import json
import os
from pathlib import Path
from typing import Optional

from pydantic import Field
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.prompts import base

from rag.chunker import chunk_documents
from rag.loader import load_documents
from rag.retriever import Retriever, create_retriever, extract_numbered_item, parse_numbered_item_query

mcp = FastMCP("DocumentMCP", log_level="ERROR")
DOCS_DIR = Path(os.getenv("DOCS_DIR", Path(__file__).resolve().parent / "data" / "docs"))
DEFAULT_INDEX_DIR = Path(__file__).resolve().parent / "data" / "index"
_retriever: Optional[Retriever] = None


def get_retriever() -> Retriever:
    """Lazily build and cache the document retriever for DOCS_DIR."""
    global _retriever
    if _retriever is None:
        docs = load_documents(DOCS_DIR)
        chunks = chunk_documents(docs)
        index_dir = os.getenv("EMBEDDING_INDEX_DIR", str(DEFAULT_INDEX_DIR))
        _retriever = create_retriever(chunks, index_dir=index_dir)
    return _retriever

docs = {
    "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
    "report.pdf": "The report details the state of a 20m condenser tower.",
    "financials.docx": "These financials outline the project's budget and expenditures.",
    "outlook.pdf": "This document presents the projected future performance of the system.",
    "plan.md": "The plan outlines the steps for the project's implementation.",
    "spec.txt": "These specifications define the technical requirements for the equipment.",
}

# TODO: Write a tool to read a document
@mcp.tool(
    name="read_doc_contents",
    description="Read the contents of a document and return it as a string.",
)
def read_document(
    doc_id: str = Field(description="Id of the document to read"),
):
    if doc_id not in docs:
        raise ValueError(f"Doc with id {doc_id} not found")

    return docs[doc_id]

# TODO: Write a tool to edit a document
@mcp.tool(
    name="edit_document",
    description="Edit a document by replacing a string in the documents content with a new string",
)
def edit_document(
    doc_id: str = Field(description="Id of the document that will be edited"),
    old_str: str = Field(
        description="The text to replace. Must match exactly, including whitespace"
    ),
    new_str: str = Field(
        description="The new text to insert in place of the old text"
    ),
):
    if doc_id not in docs:
        raise ValueError(f"Doc with id {doc_id} not found")
    if not isinstance(old_str, str) or not old_str.strip():
        raise ValueError(
            "old_str is empty. Read the document first with read_doc_contents and pass an exact non-empty existing snippet as old_str."
        )
    count = docs[doc_id].count(old_str)
    if count == 0:
        raise ValueError(
            "old_str not found in document. Read the document first with read_doc_contents and copy an exact existing snippet as old_str."
        )
    if count > 1:
        raise ValueError(
            f"old_str found {count} times in document. Read the document first with read_doc_contents and pass a longer unique snippet as old_str."
        )

    docs[doc_id] = docs[doc_id].replace(old_str, new_str, 1)


@mcp.tool(
    name="search_knowledge_base",
    description=(
        "Search the loaded knowledge base documents in data/docs for specific document facts ONLY "
        "(do not use for greetings or general chat). Returns top matching chunks with sources and scores."
    ),
)
def search_knowledge_base(
    query: str = Field(description="Search query to match against the knowledge base"),
    top_k: int = Field(default=3, description="Maximum number of matching chunks to return"),
) -> str:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    results = get_retriever().search(query, top_k=top_k)
    item_num = parse_numbered_item_query(query)
    if item_num is not None and not results:
        return json.dumps(
            {
                "not_found": True,
                "item_number": item_num,
                "message": f"I could not locate item {item_num} in the knowledge base.",
            },
            indent=2,
        )
    payload = []
    for r in results:
        entry = {
            "source": r.source,
            "chunk_index": r.chunk.chunk_index,
            "score": round(r.score, 4),
            "text": r.text,
        }
        if item_num is not None:
            extracted = extract_numbered_item(r.text, item_num)
            if extracted is not None:
                ext_text, _ = extracted
                entry["extracted_item"] = ext_text
                entry["text"] = f"[Extracted item {item_num} — answer ONLY from this item]\n{ext_text}"
        payload.append(entry)
    return json.dumps(payload, indent=2)

# TODO: Write a resource to return all doc id's
@mcp.resource(
        "docs://documents", 
        mime_type="application/json"
        )
def list_docs() -> list[str]:
    return list(docs.keys())

# TODO: Write a resource to return the contents of a particular doc
@mcp.resource(
        "docs://documents/{doc_id}", 
        mime_type="text/plain"
        )
def fetch_doc(doc_id: str) -> str:
    if doc_id not in docs:
        raise ValueError(f"Doc with id {doc_id} not found")
    return docs[doc_id]

# TODO: Write a prompt to rewrite a doc in markdown format
@mcp.prompt(
    name="format",
    description="Rewrites the contents of the document in Markdown format.",
)
def format_document(
    doc_id: str = Field(description="Id of the document to format"),
) -> list[base.Message]:
    prompt = f"""
    Your goal is to reformat a document to be written with markdown syntax.

    The id of the document you need to reformat is:
    <document_id>
    {doc_id}
    </document_id>

    Add in headers, bullet points, tables, etc as necessary. Feel free to add in extra text, but don't change the meaning of the report.
    Use the 'edit_document' tool to edit the document. After the document has been edited, respond with the final version of the doc. Don't explain your changes.
    """

    return [base.UserMessage(prompt)]

@mcp.prompt(
    name="summarize",
    description="Summarizes the contents of a document.",
)
def summarize_document(
    doc_id: str = Field(description="Id of the document to summarize"),
) -> list[base.Message]:
    prompt = f"""
    Your goal is to provide a clear and concise summary of a document.

    The id of the document you need to summarize is:
    <document_id>
    {doc_id}
    </document_id>

    Use the 'read_doc_contents' tool to read the document if its contents are not already provided.
    Respond with a concise bullet-point summary covering the key information in the document.
    """

    return [base.UserMessage(prompt)]

if __name__ == "__main__":
    mcp.run(transport="stdio")