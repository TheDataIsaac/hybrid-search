"""Chunk every document, embed the chunks and save the index to data/index/."""

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np

from ..ingest.convert import load_documents
from ..paths import INDEX_DIR
from .chunking import MAX_CHARS, MAX_TOKENS, estimate_tokens, split_into_chunks
from .embeddings import Embedder


def make_chunks(
    documents: list[dict],
    max_chars: int = MAX_CHARS,
    max_tokens: int | None = MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict]:
    """Cut every document into chunks. Each chunk keeps its lesson's title, section and link."""
    count_tokens = token_counter or estimate_tokens
    chunks = []
    for doc in documents:
        prefix = f"{doc['title']}. {doc['section']}.\n"
        body_max_tokens = max(1, max_tokens - count_tokens(prefix)) if max_tokens is not None else None
        pieces = split_into_chunks(
            doc["text"],
            max_chars=max_chars,
            max_tokens=body_max_tokens,
            token_counter=count_tokens,
        )
        for position, piece in enumerate(pieces):
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "doc_id": doc["doc_id"],
                    "position": position,  # which piece of the lesson this is (0 = first)
                    "title": doc["title"],
                    "section": doc["section"],
                    "source_url": doc["source_url"],
                    "text": piece,
                    "search_text": f"{prefix}{piece}",
                }
            )
    return chunks


def build_index():
    started = time.time()
    embedder = Embedder()
    # Leave 6 tokens of headroom below the model's max sequence length for special tokens.
    model_limit = max(32, getattr(embedder.model, "max_seq_length", 256) - 6)
    chunks = make_chunks(load_documents(), max_tokens=model_limit, token_counter=embedder.count_tokens)

    print(f"{len(chunks)} chunks from {len({c['doc_id'] for c in chunks})} documents. Making embeddings...")
    embeddings = embedder.encode([c["search_text"] for c in chunks], show_progress=True)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(INDEX_DIR / "embeddings.npy", embeddings)
    (INDEX_DIR / "index_meta.json").write_text(
        json.dumps(
            {
                "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "model": embedder.model_name,
                "chunks": len(chunks),
                "embedding_shape": list(embeddings.shape),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"Done in {time.time() - started:.0f} seconds. Saved to {INDEX_DIR}")


if __name__ == "__main__":
    build_index()
