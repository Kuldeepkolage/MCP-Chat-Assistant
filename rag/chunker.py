from dataclasses import dataclass

from rag.loader import LoadedDocument


@dataclass(frozen=True)
class Chunk:
    """A text chunk with source file and character position metadata."""

    chunk_id: str
    source: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    """Split text into overlapping chunks while preserving source and character offsets."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    start = 0
    length = len(cleaned)
    chunk_index = 0

    while start < length:
        end = min(start + chunk_size, length)

        # Snap to a nearby whitespace boundary when not at the end of the text.
        if end < length:
            split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk_{chunk_index}",
                    source=source,
                    text=piece,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_index += 1

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    """Chunk all loaded documents with consistent chunk_size and overlap."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_text(
                text=doc.text,
                source=doc.source,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return all_chunks
