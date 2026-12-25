"""Search engine: BM25 and dense retrieval, merged with reciprocal rank fusion.

mode is "bm25", "dense" or "hybrid" (default).
"""

import json
from pathlib import Path

import numpy as np

from ..paths import INDEX_DIR
from .bm25 import BM25
from .embeddings import Embedder
from .fusion import reciprocal_rank_fusion

CANDIDATES = 50  # how many top lessons each method passes on to the merge
VALID_MODES = ("hybrid", "dense", "bm25")


def _validate_index(chunks: list[dict], embeddings: np.ndarray | None, embedder, meta_path: Path | None) -> None:
    if embeddings is not None:
        if embeddings.ndim != 2:
            raise ValueError(
                f"Embeddings must be a 2D array, got shape {embeddings.shape}. Rebuild with `python -m hybrid_search index`."
            )
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Index mismatch: {len(embeddings)} embeddings for {len(chunks)} chunks. "
                "Rebuild with `python -m hybrid_search index`."
            )
    if meta_path is None or not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_chunks = meta.get("chunks")
    if meta_chunks is not None and meta_chunks != len(chunks):
        raise ValueError(
            f"index_meta.json lists {meta_chunks} chunks, but chunks.json has {len(chunks)}. "
            "Rebuild with `python -m hybrid_search index`."
        )
    meta_shape = meta.get("embedding_shape")
    if embeddings is not None and meta_shape is not None and list(embeddings.shape) != list(meta_shape):
        raise ValueError(
            f"index_meta.json expects embedding shape {meta_shape}, got {list(embeddings.shape)}. "
            "Rebuild with `python -m hybrid_search index`."
        )
    meta_model = meta.get("model")
    embedder_model = getattr(embedder, "model_name", None)
    if meta_model is not None and embedder_model is not None and meta_model != embedder_model:
        raise ValueError(
            f"Index was built with model {meta_model!r}, but embedder uses {embedder_model!r}. "
            "Rebuild with `python -m hybrid_search index`."
        )


class SearchEngine:
    def __init__(
        self,
        chunks: list[dict] | None = None,
        embeddings: np.ndarray | None = None,
        embedder=None,
        index_dir: Path | None = None,
    ):
        """Load the saved index from data/index/, or use the chunks, embeddings and embedder given.

        The tests pass a few hand-made chunks and a small stand-in embedder, so they run without the model or the index.
        """
        meta_path: Path | None = None
        if chunks is None:
            if embeddings is not None:
                raise ValueError("chunks must be provided when embeddings are passed directly.")
            directory = index_dir or INDEX_DIR
            if not (directory / "chunks.json").exists() or not (directory / "embeddings.npy").exists():
                raise SystemExit("No index yet. Run:  python -m hybrid_search index")
            chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
            embeddings = np.load(directory / "embeddings.npy")
            meta_path = directory / "index_meta.json"
        self.embedder = embedder or Embedder()
        _validate_index(chunks, embeddings, self.embedder, meta_path)
        self.chunks = chunks
        self.embeddings = embeddings
        self.bm25 = BM25([c["search_text"] for c in self.chunks])

    def _best_chunk_per_lesson(self, chunk_order: list[int], limit: int) -> list[tuple[str, int]]:
        """Keep the highest-ranked chunk for each lesson, in rank order, up to limit lessons."""
        best: list[tuple[str, int]] = []
        seen: set[str] = set()
        for chunk_number in chunk_order:
            doc_id = self.chunks[chunk_number]["doc_id"]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            best.append((doc_id, chunk_number))
            if len(best) == limit:
                break
        return best

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict]:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}. Expected one of: {', '.join(VALID_MODES)}.")
        if mode in ("dense", "hybrid") and self.embeddings is None:
            raise ValueError("Embeddings are required for dense or hybrid search.")
        if top_k <= 0 or not self.chunks:
            return []

        candidate_limit = max(CANDIDATES, top_k)
        dense_lessons: list[tuple[str, int]] = []
        bm25_lessons: list[tuple[str, int]] = []

        # Meaning search: only run for dense and hybrid, so bm25 never loads PyTorch/MiniLM.
        if mode in ("dense", "hybrid"):
            question_vector = self.embedder.encode([query])[0]
            dense_scores = self.embeddings @ question_vector
            dense_order = [int(i) for i in np.argsort(-dense_scores)]
            dense_lessons = self._best_chunk_per_lesson(dense_order, candidate_limit)

        # Keyword search. Chunks with no matching word are not results.
        if mode in ("bm25", "hybrid"):
            keyword_scores = self.bm25.scores(query)
            keyword_order = [int(i) for i in np.argsort(-keyword_scores) if keyword_scores[i] > 0]
            bm25_lessons = self._best_chunk_per_lesson(keyword_order, candidate_limit)

        dense_place = {doc_id: place for place, (doc_id, _) in enumerate(dense_lessons, start=1)}
        bm25_place = {doc_id: place for place, (doc_id, _) in enumerate(bm25_lessons, start=1)}
        dense_chunk = dict(dense_lessons)
        bm25_chunk = dict(bm25_lessons)

        # Deduplicating to best chunk per lesson BEFORE RRF lets hits on different chunks of the
        # same lesson reinforce each other instead of splitting the lesson's rank score.
        if mode == "dense":
            ranked_docs = [doc_id for doc_id, _ in dense_lessons]
        elif mode == "bm25":
            ranked_docs = [doc_id for doc_id, _ in bm25_lessons]
        else:
            ranked_docs = [
                doc_id
                for doc_id, _score in reciprocal_rank_fusion(
                    [[doc_id for doc_id, _ in dense_lessons], [doc_id for doc_id, _ in bm25_lessons]]
                )
            ]

        results = []
        for doc_id in ranked_docs[:top_k]:
            d_place = dense_place.get(doc_id)
            b_place = bm25_place.get(doc_id)
            if d_place is None:
                chunk_number = bm25_chunk[doc_id]
            elif b_place is None or d_place <= b_place:
                chunk_number = dense_chunk[doc_id]
            else:
                chunk_number = bm25_chunk[doc_id]
            chunk = self.chunks[chunk_number]
            results.append(
                {
                    "rank": len(results) + 1,
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "source_url": chunk["source_url"],
                    "text": chunk["text"],
                    "dense_place": d_place,  # where meaning search put this lesson (None = not in its list)
                    "bm25_place": b_place,  # where keyword search put it
                }
            )
        return results


def search_command(query: str, top_k: int, mode: str):
    engine = SearchEngine()
    for result in engine.search(query, top_k=top_k, mode=mode):
        print(f"{result['rank']}. {result['title']}   [{result['section']}]")
        print(f"   meaning-search place: {result['dense_place']} | keyword place: {result['bm25_place']}")
        print(f"   {result['source_url']}")
        print("   " + " ".join(result["text"].split())[:170] + "...\n")
