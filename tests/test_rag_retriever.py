import pytest

from rag.chunker import Chunk
from rag.retriever import BM25Retriever, RetrievalResult, Retriever


def make_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="python.md::chunk_0",
            source="python.md",
            text="Python asyncio provides async and await syntax for concurrent I/O.",
            chunk_index=0,
            start_char=0,
            end_char=66,
        ),
        Chunk(
            chunk_id="mcp.md::chunk_0",
            source="mcp.md",
            text="Model Context Protocol defines tools, resources, and prompts over stdio.",
            chunk_index=0,
            start_char=0,
            end_char=72,
        ),
        Chunk(
            chunk_id="qa.md::chunk_0",
            source="qa.md",
            text="Regression testing verifies that existing features still pass after edits.",
            chunk_index=0,
            start_char=0,
            end_char=74,
        ),
    ]


def test_bm25_implements_retriever_interface():
    retriever = BM25Retriever(make_chunks())
    assert isinstance(retriever, Retriever)


def test_bm25_search_ranks_relevant_chunk_first():
    retriever = BM25Retriever(make_chunks())
    results = retriever.search("tools resources prompts stdio", top_k=2)

    assert len(results) == 2
    assert all(isinstance(r, RetrievalResult) for r in results)
    assert results[0].source == "mcp.md"
    assert results[0].score >= results[1].score
    assert "Model Context Protocol" in results[0].text


def test_bm25_search_handles_empty_corpus_and_empty_query():
    empty_retriever = BM25Retriever([])
    assert empty_retriever.search("anything", top_k=3) == []

    retriever = BM25Retriever(make_chunks())
    assert retriever.search("   ", top_k=3) == []


def test_bm25_search_validates_top_k():
    retriever = BM25Retriever(make_chunks())
    with pytest.raises(ValueError):
        retriever.search("python", top_k=0)
