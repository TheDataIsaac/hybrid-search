"""Chunk every document, embed the chunks and save the index to data/index/."""

import json
import time
from datetime import UTC, datetime

import numpy as np

from ..ingest.convert import load_documents
from ..paths import INDEX_DIR
from .chunking import split_into_chunks
from .embeddings import Embedder


def make_chunks(documents: list[dict]) -> list[dict]:
    """Cut every document into chunks. Each chunk keeps its lesson's title, section and link."""
    chunks = []
    for doc in documents:
        for position, piece in enumerate(split_into_chunks(doc["text"])):
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "doc_id": doc["doc_id"],
                    "position": position,  # which piece of the lesson this is (0 = first)
                    "title": doc["title"],
                    "section": doc["section"],
                    "source_url": doc["source_url"],
                    "text": piece,
                    "search_text": f"{doc['title']}. {doc['section']}.\n{piece}",
                }
            )
    return chunks


def build_index():
    started = time.time()
    chunks = make_chunks(load_documents())

    print(f"{len(chunks)} chunks from {len({c['doc_id'] for c in chunks})} documents. Making embeddings...")
    embedder = Embedder()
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
