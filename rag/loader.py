import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pypdf

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class LoadedDocument:
    """Represents a loaded document with extracted plain text."""

    source: str
    path: str
    text: str
    page_count: Optional[int] = None


@dataclass(frozen=True)
class SkippedFile:
    """Represents a file skipped during loading along with the reason."""

    source: str
    reason: str


def _extract_pdf_text(path: Path) -> tuple[str, int]:
    reader = pypdf.PdfReader(str(path))
    pages_text = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages_text), len(reader.pages)


def load_documents_with_report(
    docs_dir: str | Path,
    min_text_chars: int = 20,
    deduplicate: bool = True,
    allowed_files: Optional[set[str]] = None,
) -> tuple[list[LoadedDocument], list[SkippedFile]]:
    """Load .md, .txt, and .pdf files from docs_dir, skipping unreadable/empty files."""
    root = Path(docs_dir)
    if not root.exists():
        return [], []

    documents: list[LoadedDocument] = []
    skipped: list[SkippedFile] = []
    seen_hashes: set[str] = set()

    for path in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue
        if allowed_files is not None and path.name not in allowed_files:
            continue

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            skipped.append(SkippedFile(source=path.name, reason=f"unsupported extension ({ext or 'none'})"))
            continue

        page_count: Optional[int] = None
        try:
            if ext == ".pdf":
                text, page_count = _extract_pdf_text(path)
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            skipped.append(SkippedFile(source=path.name, reason=f"read error: {exc}"))
            continue

        normalized = " ".join(text.split())
        if len(normalized) < min_text_chars:
            skipped.append(
                SkippedFile(
                    source=path.name,
                    reason=f"too little extractable text ({len(normalized)} chars; likely scanned)",
                )
            )
            continue

        if deduplicate:
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                skipped.append(SkippedFile(source=path.name, reason="duplicate content"))
                continue
            seen_hashes.add(digest)

        documents.append(
            LoadedDocument(
                source=path.name,
                path=str(path),
                text=text,
                page_count=page_count,
            )
        )

    return documents, skipped


def load_documents(
    docs_dir: str | Path,
    min_text_chars: int = 20,
    deduplicate: bool = True,
    allowed_files: Optional[set[str]] = None,
) -> list[LoadedDocument]:
    """Load all valid documents from docs_dir."""
    docs, _ = load_documents_with_report(
        docs_dir=docs_dir,
        min_text_chars=min_text_chars,
        deduplicate=deduplicate,
        allowed_files=allowed_files,
    )
    return docs
