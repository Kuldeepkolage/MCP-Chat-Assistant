from pathlib import Path
from unittest.mock import patch

import pytest

from rag.chunker import chunk_documents, chunk_text
from rag.loader import LoadedDocument, load_documents_with_report


def test_loader_reads_md_and_txt_and_skips_unsupported(tmp_path: Path):
    (tmp_path / "notes.md").write_text("# Heading\nSome markdown content here.", encoding="utf-8")
    (tmp_path / "readme.txt").write_text("Plain text document with enough words.", encoding="utf-8")
    (tmp_path / "ignored.docx").write_bytes(b"fake docx")
    (tmp_path / "tiny.txt").write_text("hi", encoding="utf-8")

    docs, skipped = load_documents_with_report(tmp_path)

    assert [d.source for d in docs] == ["notes.md", "readme.txt"]
    reasons = {s.source: s.reason for s in skipped}
    assert "unsupported extension" in reasons["ignored.docx"]
    assert "too little extractable text" in reasons["tiny.txt"]


def test_loader_reads_pdf_and_skips_scanned_pdf(tmp_path: Path):
    good_pdf = tmp_path / "good.pdf"
    empty_pdf = tmp_path / "scanned.pdf"
    good_pdf.write_bytes(b"%PDF-1.4 dummy")
    empty_pdf.write_bytes(b"%PDF-1.4 dummy")

    class FakePage:
        def __init__(self, text: str):
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, path_str: str):
            if path_str.endswith("good.pdf"):
                self.pages = [FakePage("Page one text with plenty of words."), FakePage("Page two.")]
            else:
                self.pages = [FakePage("")]

    with patch("rag.loader.pypdf.PdfReader", side_effect=FakeReader):
        docs, skipped = load_documents_with_report(tmp_path)

    assert len(docs) == 1
    assert docs[0].source == "good.pdf"
    assert docs[0].page_count == 2
    assert "Page one text" in docs[0].text
    assert len(skipped) == 1
    assert skipped[0].source == "scanned.pdf"


def test_loader_deduplicates_identical_files(tmp_path: Path):
    text = "Repeated content that appears in two identical files."
    (tmp_path / "a.txt").write_text(text, encoding="utf-8")
    (tmp_path / "a - Copy.txt").write_text(text, encoding="utf-8")

    docs, skipped = load_documents_with_report(tmp_path)
    assert len(docs) == 1
    assert len(skipped) == 1
    assert skipped[0].reason == "duplicate content"


def test_chunk_text_preserves_source_positions_and_overlap():
    text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_text(text, source="sample.md", chunk_size=100, overlap=20)

    assert len(chunks) > 2
    for idx, ch in enumerate(chunks):
        assert ch.source == "sample.md"
        assert ch.chunk_index == idx
        assert ch.chunk_id == f"sample.md::chunk_{idx}"
        assert 0 <= ch.start_char < ch.end_char <= len(text)
        assert len(ch.text) <= 100

    # Consecutive chunks should overlap in character positions
    assert chunks[1].start_char < chunks[0].end_char


def test_chunk_text_validates_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello", source="a.txt", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", source="a.txt", chunk_size=50, overlap=50)


def test_chunk_documents_aggregates_all_sources():
    docs = [
        LoadedDocument(source="a.md", path="a.md", text="Alpha " * 40),
        LoadedDocument(source="b.txt", path="b.txt", text="Beta " * 40),
    ]
    chunks = chunk_documents(docs, chunk_size=80, overlap=10)
    sources = {c.source for c in chunks}
    assert sources == {"a.md", "b.txt"}
