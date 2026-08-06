"""Embedding + Qdrant storage and search."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.chunker import Chunk
from src.config import (
    COLLECTION_NAME,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    QDRANT_URL,
    TOP_K,
)


@dataclass(frozen=True)
class Hit:
    doc: str
    case: str
    page: int
    text: str
    score: float


@lru_cache(maxsize=1)
def _embedder() -> TextEmbedding:
    """Loaded once; first call downloads ~80MB of ONNX weights."""
    return TextEmbedding(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=60)
        client.get_collections()  # forces a connection attempt
        return client
    except Exception as exc:
        raise RuntimeError(
            f"Cannot reach Qdrant at {QDRANT_URL}. Is `docker compose up -d` running?"
        ) from exc


def reset_collection() -> None:
    """Drop and recreate the collection so ingestion is idempotent."""
    client = _client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


def index_chunks(chunks: list[Chunk], upsert_size: int = 256) -> int:
    """Embed and upsert chunks in batches. Returns the number written.

    `chunks` is fully materialised by the caller; the embedder consumes it as a
    generator and yields vectors in order, so `chunks[i]` is the source of the
    i-th vector. Only the upsert buffer is bounded, not the chunk list.
    """
    client = _client()
    total = len(chunks)
    buffer: list[PointStruct] = []
    written = 0

    stream = _embedder().embed((c.embed_text for c in chunks), batch_size=64)
    for i, vector in enumerate(stream):
        chunk = chunks[i]
        buffer.append(
            PointStruct(
                id=i,
                vector=vector.tolist(),
                payload={
                    "doc": chunk.doc,
                    "case": chunk.case,
                    "page": chunk.page,
                    "text": chunk.text,
                },
            )
        )
        if len(buffer) >= upsert_size:
            client.upsert(COLLECTION_NAME, points=buffer)
            written += len(buffer)
            buffer.clear()
            print(f"  embedded {written}/{total}", end="\r", flush=True)

    if buffer:
        client.upsert(COLLECTION_NAME, points=buffer)
        written += len(buffer)

    print(f"  embedded {written}/{total}")
    return written


def search(question: str, top_k: int = TOP_K) -> list[Hit]:
    """Retrieve the most similar chunks for a question."""
    client = _client()
    # BGE models expect a query-side instruction prefix; query_embed handles it.
    vector = next(iter(_embedder().query_embed(question))).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=top_k,
        with_payload=True,
    ).points

    return [
        Hit(
            doc=p.payload["doc"],
            case=p.payload["case"],
            page=int(p.payload["page"]),
            text=p.payload["text"],
            score=float(p.score),
        )
        for p in results
    ]
