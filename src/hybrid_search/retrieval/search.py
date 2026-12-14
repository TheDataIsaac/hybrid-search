"""Search engine: BM25 and dense retrieval, merged with reciprocal rank fusion.

mode is "bm25", "dense" or "hybrid" (default).
"""

import json

import numpy as np

from ..paths import INDEX_DIR
from .bm25 import BM25
from .embeddings import Embedder
from .fusion import reciprocal_rank_fusion

CANDIDATES = 50  # how many top chunks each method passes on to the merge


class SearchEngine:
    def __init__(self, chunks: list[dict] | None = None, embeddings: np.ndarray | None = None, embedder=None):
        """Load the saved index from data/index/, or use the chunks, embeddings and embedder given.

        The tests pass a few hand-made chunks and a small stand-in embedder, so they run without the model or the index.
        """
        if chunks is None:
            if not (INDEX_DIR / "chunks.json").exists():
                raise SystemExit("No index yet. Run:  python -m hybrid_search index")
            chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
            embeddings = np.load(INDEX_DIR / "embeddings.npy")
        self.chunks = chunks
        self.embeddings = embeddings
        self.bm25 = BM25([c["search_text"] for c in self.chunks])
        self.embedder = embedder or Embedder()

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict]:
        # Meaning search: cosine similarity of the question with every chunk.
        question_vector = self.embedder.encode([query])[0]
        dense_scores = self.embeddings @ question_vector
        dense = [int(i) for i in np.argsort(-dense_scores)[:CANDIDATES]]

        # Keyword search. Chunks with no matching word are not results.
        keyword_scores = self.bm25.scores(query)
        keyword_order = np.argsort(-keyword_scores)[:CANDIDATES]
        bm25 = [int(i) for i in keyword_order if keyword_scores[i] > 0]

        if mode == "dense":
            ranking = dense
        elif mode == "bm25":
            ranking = bm25
        else:
            ranking = [chunk for chunk, _score in reciprocal_rank_fusion([dense, bm25])]

        dense_place = {chunk: place for place, chunk in enumerate(dense, start=1)}
        bm25_place = {chunk: place for place, chunk in enumerate(bm25, start=1)}

        # Show each lesson once, at its best chunk.
        results, seen = [], set()
        for chunk_number in ranking:
            chunk = self.chunks[chunk_number]
            if chunk["doc_id"] in seen:
                continue
            seen.add(chunk["doc_id"])
            results.append(
                {
                    "rank": len(results) + 1,
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "source_url": chunk["source_url"],
                    "text": chunk["text"],
                    "dense_place": dense_place.get(chunk_number),  # where meaning search put this chunk (None = not in its list)
                    "bm25_place": bm25_place.get(chunk_number),  # where keyword search put it
                }
            )
            if len(results) == top_k:
                break
        return results


def search_command(query: str, top_k: int, mode: str):
    engine = SearchEngine()
    for result in engine.search(query, top_k=top_k, mode=mode):
        print(f"{result['rank']}. {result['title']}   [{result['section']}]")
        print(f"   meaning-search place: {result['dense_place']} | keyword place: {result['bm25_place']}")
        print(f"   {result['source_url']}")
        print("   " + " ".join(result["text"].split())[:170] + "...\n")
