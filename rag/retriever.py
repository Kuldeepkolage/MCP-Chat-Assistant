import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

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
