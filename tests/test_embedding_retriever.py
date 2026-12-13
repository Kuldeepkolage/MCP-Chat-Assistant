from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rag.chunker import Chunk
from rag.retriever import (
    BM25Retriever,
    EmbeddingRetriever,
    OllamaEmbedder,
    Retriever,
    create_retriever,
)

VOCAB = [
    "mcp",
    "tools",
    "ollama",
    "python",
    "videowaves",
    "engineer",
    "mumbai",
    "wallet",
    "inr",
    "kundali",
]


def fake_deterministic_embedder(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        lowered = text.lower()
        vectors.append([float(lowered.count(tok)) for tok in VOCAB])
    return vectors


def make_chunks() -> list[Chunk]:
    return [
        Chunk("a::0", "mcp.md", "MCP tools connect Ollama to Python servers.", 0, 0, 42),
        Chunk("b::0", "videowaves.pdf", "Videowaves hires Video Engineer in Mumbai.", 0, 0, 42),
        Chunk("c::0", "mxastro.pdf", "Wallet amounts are stored in INR with Kundali tools.", 0, 0, 52),
    ]


def test_embedding_retriever_implements_interface_and_ranks_matches():
    retriever = EmbeddingRetriever(make_chunks(), embedder=fake_deterministic_embedder)
    assert isinstance(retriever, Retriever)

    results = retriever.search("Videowaves Engineer Mumbai", top_k=2)
    assert len(results) == 2
    assert results[0].source == "videowaves.pdf"
    assert results[0].score > results[1].score


def test_embedding_retriever_persists_and_reloads_index(tmp_path: Path):
    index_dir = tmp_path / "emb_index"
    calls = {"count": 0}

    def counting_embedder(texts: list[str]) -> list[list[float]]:
        calls["count"] += 1
        return fake_deterministic_embedder(texts)

    retriever = EmbeddingRetriever(
        make_chunks(),
        embedder=counting_embedder,
        index_dir=index_dir,
        model_name="fake-embed",
    )
    assert calls["count"] == 1
    assert (index_dir / "embeddings.npy").exists()
    assert (index_dir / "metadata.json").exists()

    # Re-initializing against same index_dir and chunks should load from disk without calling embedder
    cached = EmbeddingRetriever(
        make_chunks(),
        embedder=counting_embedder,
        index_dir=index_dir,
        model_name="fake-embed",
    )
    assert calls["count"] == 1
    assert cached.search("Wallet INR Kundali", top_k=1)[0].source == "mxastro.pdf"

    # Explicit load() also works
    loaded = EmbeddingRetriever.load(index_dir, embedder=counting_embedder)
    assert loaded.search("MCP Python", top_k=1)[0].source == "mcp.md"


def test_embedding_retriever_handles_empty_and_invalid_top_k():
    empty = EmbeddingRetriever([], embedder=fake_deterministic_embedder)
    assert empty.search("anything", top_k=3) == []

    retriever = EmbeddingRetriever(make_chunks(), embedder=fake_deterministic_embedder)
    assert retriever.search("   ", top_k=2) == []
    with pytest.raises(ValueError):
        retriever.search("mcp", top_k=0)


def test_ollama_embedder_calls_ollama_embed():
    embedder = OllamaEmbedder(model="nomic-embed-text")
    fake_resp = SimpleNamespace(embeddings=[[0.1, 0.2], [0.3, 0.4]])
    with patch("rag.retriever.ollama.embed", return_value=fake_resp) as mock_embed:
        vecs = embedder(["hello", "world"])

    mock_embed.assert_called_once_with(model="nomic-embed-text", input=["hello", "world"])
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]


def test_create_retriever_switches_by_arg_or_env(monkeypatch):
    chunks = make_chunks()
    assert isinstance(create_retriever(chunks, retriever_type="bm25"), BM25Retriever)

    emb = create_retriever(
        chunks,
        retriever_type="embeddings",
        embedder=fake_deterministic_embedder,
    )
    assert isinstance(emb, EmbeddingRetriever)

    monkeypatch.delenv("RETRIEVER_TYPE", raising=False)
    with patch("rag.retriever.ollama.embed") as mock_embed:
        assert isinstance(create_retriever(chunks), BM25Retriever)
        mock_embed.assert_not_called()

    monkeypatch.setenv("RETRIEVER_TYPE", "bm25")
    assert isinstance(create_retriever(chunks), BM25Retriever)

    with pytest.raises(ValueError, match="Unsupported retriever type"):
        create_retriever(chunks, retriever_type="invalid")
