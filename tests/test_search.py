"""Tests for SearchEngine.search: the three modes, one result per lesson, and empty or odd questions.

These build a tiny engine in memory (see helpers.py), so they need no index on disk and no model download.
"""

import json

import numpy as np
import pytest
from helpers import make_engine, make_lesson

from hybrid_search.retrieval.search import SearchEngine


class FixedEmbedder:
    """Always returns the same question vector, so a test can choose exactly what meaning search sees."""

    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype="float32")

    def encode(self, texts, show_progress=False):
        return np.array([self.vector for _ in texts])


def chunk(doc_id: str, text: str) -> dict:
    return {"doc_id": doc_id, "title": doc_id, "section": "s", "source_url": "u", "text": text, "search_text": text}


def test_dense_mode_orders_chunks_by_cosine_similarity():
    chunks = [chunk("far", "alpha"), chunk("close", "beta"), chunk("middle", "gamma")]
    # Vectors of length 1, so the dot product with the question is the cosine similarity.
    embeddings = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]], dtype="float32")
    engine = SearchEngine(chunks=chunks, embeddings=embeddings, embedder=FixedEmbedder([1.0, 0.0]))
    results = engine.search("anything", top_k=3, mode="dense")
    assert [r["doc_id"] for r in results] == ["close", "middle", "far"]
    assert [r["dense_place"] for r in results] == [1, 2, 3]


def test_hybrid_puts_a_chunk_both_methods_like_first():
    chunks = [chunk("keyword_only", "having clause"), chunk("both", "having groups"), chunk("meaning_only", "totals")]
    # Meaning search: meaning_only first, both second, keyword_only last.
    embeddings = np.array([[0.0, 1.0], [0.8, 0.6], [1.0, 0.0]], dtype="float32")
    engine = SearchEngine(chunks=chunks, embeddings=embeddings, embedder=FixedEmbedder([1.0, 0.0]))
    # Keyword search: "having" and "groups" both match "both", only "having" matches keyword_only.
    assert engine.search("having groups", top_k=1, mode="bm25")[0]["doc_id"] == "both"
    assert engine.search("having groups", top_k=1, mode="dense")[0]["doc_id"] == "meaning_only"
    assert engine.search("having groups", top_k=1, mode="hybrid")[0]["doc_id"] == "both"


LONG_LESSON = make_lesson(
    "joins",
    "Joining tables",
    # Two paragraphs of about 600 characters each, so the lesson becomes two chunks.
    ("An inner join combines rows from two tables where the join columns match. " * 8)
    + "\n\n"
    + ("You can filter the rows afterwards and keep only the ones you need. " * 9),
)
OTHER_LESSONS = [
    make_lesson("branches", "Git branches", "A branch is a separate line of work. Use git switch to move between branches."),
    make_lesson("lists", "Python lists", "A list keeps items in order. Use append to add an item to the end of a list."),
]


def test_each_lesson_appears_once_at_its_best_chunk():
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    assert sum(1 for c in engine.chunks if c["doc_id"] == "joins") == 2

    for mode in ("bm25", "dense", "hybrid"):
        results = engine.search("join two tables", top_k=5, mode=mode)
        doc_ids = [r["doc_id"] for r in results]
        assert doc_ids.count("joins") == 1, mode
        assert doc_ids[0] == "joins", mode
        assert results[0]["text"].startswith("An inner join"), mode  # the join paragraph, not the filter one


def test_ranks_count_up_from_one_and_top_k_is_respected():
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    results = engine.search("join tables, branches and lists", top_k=2)
    assert [r["rank"] for r in results] == [1, 2]
    # Asking for more than there are lessons returns every lesson once.
    assert len(engine.search("join tables, branches and lists", top_k=50)) == 3


def test_keyword_mode_returns_nothing_when_no_word_matches():
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    assert engine.search("matplotlib histogram", mode="bm25") == []


def test_empty_and_stopword_only_questions():
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    for question in ("", "   ", "what is the"):
        assert engine.search(question, mode="bm25") == []
        # Meaning search always returns its nearest chunks, so hybrid still answers, from meaning search alone.
        hybrid = engine.search(question, mode="hybrid")
        assert len(hybrid) == 3
        assert all(r["bm25_place"] is None for r in hybrid)


def test_results_report_where_each_method_placed_them():
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    top = engine.search("git branches", top_k=1)[0]
    assert top["doc_id"] == "branches"
    assert top["bm25_place"] == 1
    assert top["dense_place"] == 1


def test_bm25_mode_skips_embedder_and_sets_dense_place_to_none():
    class ExplodingEmbedder:
        model_name = "never-called"

        def encode(self, texts, show_progress=False):
            raise AssertionError("BM25 mode must not call embedder.encode")

    chunks = [chunk("sql", "SQL WHERE clause filters rows"), chunk("git", "Git branch guide")]
    engine = SearchEngine(chunks=chunks, embeddings=None, embedder=ExplodingEmbedder())
    results = engine.search("WHERE filters", top_k=2, mode="bm25")
    assert [r["doc_id"] for r in results] == ["sql"]
    assert results[0]["dense_place"] is None
    assert results[0]["bm25_place"] == 1


def test_lesson_level_rrf_reinforces_multi_chunk_hits():
    # Lesson "multi" has two chunks: chunk 0 is #1 in dense, chunk 1 is #1 in BM25.
    # Lesson "single" has one chunk at #2 in both dense and BM25.
    # Deduplicating per lesson BEFORE RRF gives "multi" 2/61 > "single" 2/62.
    chunks = [
        chunk("multi", "semantic overview of exception handling"),
        chunk("multi", "try except finally keyword reference"),
        chunk("single", "try except summary"),
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], dtype="float32")
    engine = SearchEngine(chunks=chunks, embeddings=embeddings, embedder=FixedEmbedder([1.0, 0.0]))

    results = engine.search("try except finally", top_k=2, mode="hybrid")
    assert [r["doc_id"] for r in results] == ["multi", "single"]
    assert results[0]["dense_place"] == 1
    assert results[0]["bm25_place"] == 1


@pytest.mark.parametrize("bad_k", [0, -1, -10])
def test_non_positive_top_k_returns_empty_list(bad_k):
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    for mode in ("bm25", "dense", "hybrid"):
        assert engine.search("join tables", top_k=bad_k, mode=mode) == []


def test_invalid_mode_raises_value_error():
    engine = make_engine([LONG_LESSON, *OTHER_LESSONS])
    with pytest.raises(ValueError, match="Unknown mode"):
        engine.search("join tables", mode="keyword")


def test_loading_index_validates_meta_and_embedding_count(tmp_path):
    chunks = [chunk("a", "first lesson"), chunk("b", "second lesson")]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    np.save(tmp_path / "embeddings.npy", embeddings)
    meta = {"model": "toy-model", "chunks": 2, "embedding_shape": [2, 2]}
    (tmp_path / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    class NamedEmbedder(FixedEmbedder):
        def __init__(self, model_name: str):
            super().__init__([1.0, 0.0])
            self.model_name = model_name

    # Matching metadata loads cleanly.
    engine = SearchEngine(index_dir=tmp_path, embedder=NamedEmbedder("toy-model"))
    assert len(engine.chunks) == 2

    # Model mismatch raises ValueError.
    with pytest.raises(ValueError, match="model"):
        SearchEngine(index_dir=tmp_path, embedder=NamedEmbedder("other-model"))

    # Chunk count mismatch in index_meta.json raises ValueError.
    (tmp_path / "index_meta.json").write_text(json.dumps({**meta, "chunks": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="chunks"):
        SearchEngine(index_dir=tmp_path, embedder=NamedEmbedder("toy-model"))

    # Vector count vs chunks.json mismatch raises ValueError even without meta.
    (tmp_path / "index_meta.json").unlink()
    np.save(tmp_path / "embeddings.npy", np.array([[1.0, 0.0]], dtype="float32"))
    with pytest.raises(ValueError, match="embeddings"):
        SearchEngine(index_dir=tmp_path, embedder=NamedEmbedder("toy-model"))


@pytest.mark.parametrize("chunks", [[chunk("a", "alpha")], []])
@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_dense_and_hybrid_require_embeddings(chunks, mode):
    engine = SearchEngine(chunks=chunks, embeddings=None, embedder=FixedEmbedder([1.0, 0.0]))
    with pytest.raises(ValueError, match="Embeddings are required"):
        engine.search("alpha", mode=mode)
    assert isinstance(engine.search("alpha", mode="bm25"), list)


def test_init_validates_embedding_dimensions_and_missing_files(tmp_path):
    chunks = [chunk("a", "alpha"), chunk("b", "beta")]
    with pytest.raises(ValueError, match="2D array"):
        SearchEngine(chunks=chunks, embeddings=np.array([1.0, 0.0], dtype="float32"), embedder=FixedEmbedder([1.0, 0.0]))

    with pytest.raises(ValueError, match="chunks must be provided"):
        SearchEngine(chunks=None, embeddings=np.array([[1.0, 0.0]], dtype="float32"), embedder=FixedEmbedder([1.0, 0.0]))

    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    with pytest.raises(SystemExit, match="No index yet"):
        SearchEngine(index_dir=tmp_path, embedder=FixedEmbedder([1.0, 0.0]))
