"""Split page text into chunks. A chunk NEVER spans two pages."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.pdf_loader import PageText


@dataclass(frozen=True)
class Chunk:
    doc: str
    case: str
    page: int
    text: str        # raw page text — this is what the citation displays
    embed_text: str  # case-prefixed text — this is what gets vectorised


def _split(text: str, size: int, overlap: int) -> list[str]:
    """Greedy fixed-size split that prefers to break on whitespace."""
    if len(text) <= size:
        return [text]

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def chunk_pages(pages: list[PageText]) -> list[Chunk]:
    """Turn page records into chunk records, preserving case/doc/page metadata.

    The case name is prepended to `embed_text` only. A judgment states its own
    name on page 1, so without this a question naming the case cannot retrieve
    anything from pages 2..N of that judgment. Because the 28 Indian Supreme Court
    judgments share heavily formulaic language, case identity in the vector is
    the main defence against cross-case retrieval contamination.
    """
    chunks: list[Chunk] = []
    for page in pages:
        for piece in _split(page.text, CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(
                Chunk(
                    doc=page.doc,
                    case=page.case,
                    page=page.page,
                    text=piece,
                    embed_text=f"Case: {page.case}\n\n{piece}",
                )
            )
    return chunks
