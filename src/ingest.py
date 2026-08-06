"""One-shot ingestion: PDFs -> chunks -> embeddings -> Qdrant."""

from __future__ import annotations

import sys
import time

from src.chunker import chunk_pages
from src.config import COLLECTION_NAME, PDF_DIR
from src.pdf_loader import load_all
from src.vector_store import index_chunks, reset_collection


def main() -> int:
    started = time.time()
    print(f"Reading PDFs from {PDF_DIR.resolve()}")
    try:
        pages = load_all(PDF_DIR)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 1

    chunks = chunk_pages(pages)
    documents = {p.doc for p in pages}
    print(f"\n{len(documents)} documents | {len(pages)} pages | {len(chunks)} chunks")

    try:
        print("Embedding (first run downloads the model, ~80MB). Several minutes.")
        reset_collection()
        written = index_chunks(chunks)
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1

    elapsed = time.time() - started
    print(
        f"Indexed {written} chunks into Qdrant collection "
        f"'{COLLECTION_NAME}' in {elapsed:.0f}s."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
