"""Central configuration. All tunables live here."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- OpenRouter ---
OPENROUTER_API_KEY: str | None = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "")
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

# --- Qdrant ---
QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME: str = "case_documents"

# --- Embeddings (local, free, no API quota) ---
EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM: int = 384

# --- Documents ---
PDF_DIR: Path = Path("data/pdfs")

# --- Chunking ---
# Chunks never cross a page boundary, so cited page numbers are exact.
# 1000/200 rather than 900/150: legal reasoning spans longer passages, and
# judgments carry a lot of low-information boilerplate per chunk.
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200

# --- Retrieval ---
# TOP_K is 8, not 5: the corpus is 28 judgments that share heavy formulaic
# language, so the true passage is often not rank 1.
TOP_K: int = 8
MIN_SCORE: float = 0.30  # below this, we don't even call the LLM

NOT_FOUND_MESSAGE: str = (
    "The information is not available in the supplied documents."
)


def use_utf8_stdio() -> None:
    """Print UTF-8 regardless of the console's default codec.

    Windows consoles default to cp1252, which cannot encode characters the
    model emits routinely (U+2011 non-breaking hyphen, en dashes), so an
    otherwise correct answer would die in `print`. Best-effort by design: a
    robustness fix must not become a new startup failure.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            pass  # older/replaced stream object; leave the default codec


def validate() -> None:
    """Fail fast with a readable message instead of a stack trace."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env.")
    if not OPENROUTER_MODEL:
        raise RuntimeError("OPENROUTER_MODEL is not set in .env.")
