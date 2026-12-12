import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from rag.chunker import Chunk


@dataclass(frozen=True)
class RetrievalResult:
    """A single retrieved chunk with its similarity/relevance score."""

    chunk: Chunk
    score: float

    @property
    def source(self) -> str:
        return self.chunk.source

    @property
    def text(self) -> str:
        return self.chunk.text


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever(ABC):
    """Common interface for all document chunk retrievers."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Return up to top_k ranked RetrievalResult items for the query."""


class BM25Retriever(Retriever):
    """Lexical BM25 retriever using rank-bm25."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        self._tokenized_corpus = [_tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self.chunks else None

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks or self._bm25 is None:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]

        return [
            RetrievalResult(chunk=self.chunks[idx], score=float(scores[idx]))
            for idx in ranked_indices
        ]


Embedder = Callable[[list[str]], list[list[float]]]


class OllamaEmbedder:
    """Callable embedder backed by ollama.embed."""

    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model or "nomic-embed-text"

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = ollama.embed(model=self.model, input=texts)
        return [list(vec) for vec in response.embeddings]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    return (matrix / safe_norms).astype(np.float32)


class EmbeddingRetriever(Retriever):
    """Dense embedding retriever using cosine similarity via NumPy."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Optional[Embedder] = None,
        index_dir: Optional[str | Path] = None,
        model_name: str = "nomic-embed-text",
        embeddings: Optional[np.ndarray] = None,
    ):
        self.chunks = list(chunks)
        self.model_name = model_name
        self.embedder: Embedder = embedder or OllamaEmbedder(model=model_name)
        self.index_dir = Path(index_dir) if index_dir else None

        if embeddings is not None:
            self._matrix = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
        elif self.index_dir and self._can_load_cached(self.index_dir):
            loaded = self.load(self.index_dir, embedder=self.embedder)
            self.chunks = loaded.chunks
            self._matrix = loaded._matrix
        elif self.chunks:
            vectors = self.embedder([c.text for c in self.chunks])
            self._matrix = _normalize_rows(np.asarray(vectors, dtype=np.float32))
            if self.index_dir:
                self.save(self.index_dir)
        else:
            self._matrix = np.zeros((0, 0), dtype=np.float32)

    def _can_load_cached(self, index_dir: Path) -> bool:
        meta_path = index_dir / "metadata.json"
        vec_path = index_dir / "embeddings.npy"
        if not (meta_path.exists() and vec_path.exists()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if meta.get("model_name") != self.model_name:
            return False
        cached_ids = [c.get("chunk_id") for c in meta.get("chunks", [])]
        current_ids = [c.chunk_id for c in self.chunks]
        return cached_ids == current_ids

    def save(self, index_dir: str | Path) -> Path:
        """Persist chunks metadata and normalized embedding matrix to disk."""
        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "embeddings.npy", self._matrix)
        metadata = {
            "model_name": self.model_name,
            "chunks": [asdict(c) for c in self.chunks],
        }
        (target / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        embedder: Optional[Embedder] = None,
    ) -> "EmbeddingRetriever":
        """Load a persisted EmbeddingRetriever index from disk."""
        target = Path(index_dir)
        meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in meta.get("chunks", [])]
        matrix = np.load(target / "embeddings.npy")
        return cls(
            chunks=chunks,
            embedder=embedder,
            model_name=meta.get("model_name", "nomic-embed-text"),
            embeddings=matrix,
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks or self._matrix.size == 0 or not query.strip():
            return []

        q_vecs = self.embedder([query])
        if not q_vecs:
            return []
        q_mat = _normalize_rows(np.asarray(q_vecs, dtype=np.float32))
        q_vec = q_mat[0]

        scores = self._matrix @ q_vec
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievalResult(chunk=self.chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in ranked_indices
        ]


def create_retriever(
    chunks: list[Chunk],
    retriever_type: Optional[str] = None,
    embed_model: Optional[str] = None,
    index_dir: Optional[str | Path] = None,
    embedder: Optional[Embedder] = None,
) -> Retriever:
    """Factory to select BM25 or embedding retriever via argument or RETRIEVER_TYPE env."""
    chosen = (retriever_type or os.getenv("RETRIEVER_TYPE", "bm25")).strip().lower()
    if chosen == "bm25":
        return BM25Retriever(chunks)
    if chosen in {"embeddings", "embedding"}:
        model = embed_model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        idx_dir = index_dir or os.getenv("EMBEDDING_INDEX_DIR")
        return EmbeddingRetriever(
            chunks=chunks,
            embedder=embedder,
            index_dir=idx_dir,
            model_name=model,
        )
    raise ValueError(f"Unsupported retriever type '{chosen}'. Expected 'bm25' or 'embeddings'.")
