"""Turning uploaded files into plain text, and splitting long text into chunks."""

from __future__ import annotations

import io
import re

_WS = re.compile(r"\s+")


class UnsupportedDocument(ValueError):
    pass


def load_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        if not text.strip():
            raise UnsupportedDocument(
                "No text layer found in this PDF (it is probably scanned). OCR is not supported yet."
            )
        return text
    if name.endswith((".txt", ".md")):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1")
    raise UnsupportedDocument(f"Unsupported file type: {filename}. Use .pdf or .txt.")


def chunk_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Split text into [start, end) spans of at most ``size`` chars.

    Breaks at a paragraph or line boundary in the last 20% of a chunk when one
    exists, so clauses are rarely cut in half; consecutive chunks overlap.
    """
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    n = len(text)
    if n <= size:
        return [(0, n)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            floor = start + int(size * 0.8)
            for sep in ("\n\n", "\n", ". "):
                cut = text.rfind(sep, floor, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        spans.append((start, end))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        # Start the next chunk at a word boundary so passages never begin mid-word.
        m = _WS.search(text, nxt, end)
        start = m.end() if m else nxt
    return spans
