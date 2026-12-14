"""Tests for SearchEngine.search: the three modes, one result per lesson, and empty or odd questions.

These build a tiny engine in memory (see helpers.py), so they need no index on disk and no model download.
"""

import numpy as np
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
