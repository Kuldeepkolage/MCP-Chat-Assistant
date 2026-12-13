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


STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "you", "your", "i", "me", "my", "we", "our", "they", "their", "it", "its",
    "this", "that", "these", "those", "what", "which", "who", "whom", "where",
    "when", "why", "how", "do", "does", "did", "have", "has", "had", "can",
    "could", "would", "should", "will", "shall", "may", "might", "must",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "and", "or", "not", "no", "yes", "so", "if", "then", "than",
    "also", "just", "very", "there", "here", "according", "documents", "document",
})


def _tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not remove_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS]


_ITEM_REF_RE = re.compile(
    r"\b(?:question|q\.?|item|problem|exercise)\s*#?\s*(\d{1,3})\b|\bq\.?(\d{1,3})\b",
    re.IGNORECASE,
)


def parse_numbered_item_query(query: str) -> Optional[int]:
    """Extract explicit numbered item reference (e.g. 'question 8', 'Q.8', 'item 3') or None."""
    m = _ITEM_REF_RE.search(query or "")
    if not m:
        return None
    raw = m.group(1) or m.group(2)
    return int(raw) if raw else None


def extract_numbered_item(text: str, item_num: int) -> Optional[tuple[str, bool]]:
    """Extract numbered item `item_num` from line-start marker up to the next marker.

    Returns (extracted_text, is_complete_in_chunk) or None if no line-start marker is found.
    """
    if not text or item_num <= 0:
        return None
    start_pat = re.compile(
        rf"(?m)^[ \t]*(?:Q\.?\s*|Question\s+|Item\s+|Problem\s+|Exercise\s+)?{item_num}(?:[.)\]:]|\s+(?=\S))"
    )
    m = start_pat.search(text)
    if not m:
        return None
    start_idx = m.start()
    rest = text[m.end() :]
    next_pat = re.compile(
        r"(?m)^[ \t]*(?:(?:Q\.?\s*|Question\s+|Item\s+|Problem\s+|Exercise\s+)?\d{1,3}(?:[.)\]:]|\s+(?=\S))|Module\s+\d+\b)"
    )
    next_m = next_pat.search(rest)
    if next_m:
        end_idx = m.end() + next_m.start()
        return text[start_idx:end_idx].strip(), True
    return text[start_idx:].strip(), False


class Retriever(ABC):
    """Common interface for all document chunk retrievers."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Return up to top_k ranked RetrievalResult items for the query."""


class BM25Retriever(Retriever):
    """Lexical BM25 retriever using rank-bm25 with stopword, zero-score, and relative-cutoff filtering."""

    def __init__(
        self,
        chunks: list[Chunk],
        relative_cutoff: float = 0.35,
        min_query_coverage: float = 0.25,
    ):
        self.chunks = list(chunks)
        self.relative_cutoff = relative_cutoff
        self.min_query_coverage = min_query_coverage
        self._tokenized_corpus = [_tokenize(chunk.text) for chunk in self.chunks]
        self._token_sets = [set(toks) for toks in self._tokenized_corpus]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self.chunks else None

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks or self._bm25 is None:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        item_num = parse_numbered_item_query(query)
        if item_num is not None:
            return self._search_numbered_item(query, item_num, top_k)

        scores = self._bm25.get_scores(query_tokens)
        unique_q = set(query_tokens)
        positive_indices = [idx for idx in range(len(scores)) if float(scores[idx]) > 0.0]
        if not positive_indices:
            # BM25Okapi yields 0/negative IDF on tiny corpora (e.g. <= 3 chunks where df >= N/2).
            # Fall back to exact query-token overlap so tiny unit-test corpora still match relevant chunks.
            if len(self.chunks) <= 3:
                overlaps = [
                    (idx, len(unique_q & self._token_sets[idx]))
                    for idx in range(len(self.chunks))
                ]
                matched = [(idx, ov) for idx, ov in overlaps if ov > 0]
                matched.sort(key=lambda item: item[1], reverse=True)
                return [
                    RetrievalResult(chunk=self.chunks[idx], score=float(ov))
                    for idx, ov in matched[:top_k]
                ]
            return []

        positive_indices.sort(key=lambda idx: scores[idx], reverse=True)
        top_idx = positive_indices[0]
        top_score = float(scores[top_idx])

        # Check query-term coverage on the top chunk for multi-term queries to reject stray single-word hits.
        if len(unique_q) >= 3:
            coverage = len(unique_q & self._token_sets[top_idx]) / len(unique_q)
            if coverage < self.min_query_coverage:
                return []

        min_score = top_score * self.relative_cutoff
        filtered = [idx for idx in positive_indices if float(scores[idx]) >= min_score][:top_k]

        return [
            RetrievalResult(chunk=self.chunks[idx], score=float(scores[idx]))
            for idx in filtered
        ]

    def _search_numbered_item(self, query: str, item_num: int, top_k: int) -> list[RetrievalResult]:
        """Locate chunks containing a line-start marker for `item_num` in matching documents."""
        stripped_query = _ITEM_REF_RE.sub(" ", query)
        other_tokens = [t for t in _tokenize(stripped_query) if t not in {"ask", "asks", "asking", "say", "says", "state", "states", "tell"}]
        other_set = set(other_tokens)

        # Prefer documents whose filename shares >= 2 query terms (e.g. "question bank"),
        # or fall back to all chunks if no filename strongly matches.
        source_scores: dict[str, int] = {}
        for chunk in self.chunks:
            if chunk.source not in source_scores:
                src_tokens = set(_tokenize(chunk.source.replace("_", " ").replace("-", " ")))
                source_scores[chunk.source] = len(other_set & src_tokens)
        best_src_ov = max(source_scores.values(), default=0)
        if best_src_ov >= 2:
            candidate_sources = {s for s, ov in source_scores.items() if ov == best_src_ov}
            matched_src_tokens = set()
            for s in candidate_sources:
                matched_src_tokens.update(_tokenize(s.replace("_", " ").replace("-", " ")))
            chunk_query_tokens = [t for t in other_tokens if t not in matched_src_tokens]
        else:
            candidate_sources = set(source_scores.keys())
            chunk_query_tokens = other_tokens

        bm25_scores = (
            self._bm25.get_scores(chunk_query_tokens)
            if (self._bm25 is not None and chunk_query_tokens)
            else [0.0] * len(self.chunks)
        )

        candidates: list[tuple[bool, float, int, int]] = []
        for idx, chunk in enumerate(self.chunks):
            if chunk.source not in candidate_sources:
                continue
            extracted = extract_numbered_item(chunk.text, item_num)
            if extracted is None:
                continue
            _, is_complete = extracted
            candidates.append((is_complete, round(float(bm25_scores[idx]), 4), -chunk.chunk_index, idx))

        if not candidates:
            return []

        candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        return [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=max(1.0, float(bm25_scores[idx]) + (10.0 if is_complete else 1.0)),
            )
            for is_complete, _, _, idx in candidates[:top_k]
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
