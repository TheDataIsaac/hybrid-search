"""Shared test helpers.

The real meaning search uses a sentence-transformers model, which is a large download. The tests use ToyEmbedder
instead: a tiny hand-written stand-in that runs instantly and gives the same answer every time.
"""

import re

import numpy as np

from hybrid_search.retrieval.index import make_chunks
from hybrid_search.retrieval.search import SearchEngine

# Each group is one "meaning". Words in the same group count towards the same dimension of the vector, so
# "combine" and "join" look alike to ToyEmbedder even though they share no letters. Words in no group are ignored,
# the way a real model knows little about rare names it never saw in training.
MEANINGS = [
    ["join", "joins", "joining", "combine", "merge", "together", "match", "matching"],
    ["table", "tables", "row", "rows", "column", "columns"],
    ["filter", "filters", "filtering", "keep", "remove", "exclude"],
    ["group", "groups", "grouped", "total", "totals", "sum", "aggregate"],
    ["branch", "branches", "parallel", "separate", "switch"],
    ["undo", "undoes", "revert", "reverse", "cancel", "mistake"],
    ["commit", "commits", "history", "snapshot", "change", "changes"],
    ["list", "lists", "item", "items", "order", "sequence", "append"],
    ["dictionary", "dictionaries", "key", "keys", "value", "values", "lookup", "pairs"],
    ["chart", "charts", "plot", "graph", "picture", "draw", "bar"],
    ["file", "files", "csv", "spreadsheet", "load", "loads", "read", "import"],
    ["stack", "stacks", "queue", "queues", "first", "last", "line"],
    ["database", "databases", "sql", "postgres", "psql", "terminal", "command", "commands"],
]
WORD_TO_MEANING = {word: number for number, group in enumerate(MEANINGS) for word in group}


class ToyEmbedder:
    """Turns text into a vector with one number per meaning, then scales it to length 1 like the real model does."""

    model_name = "toy"

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        vectors = np.zeros((len(texts), len(MEANINGS)), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                if word in WORD_TO_MEANING:
                    vectors[row, WORD_TO_MEANING[word]] += 1
            length = np.linalg.norm(vectors[row])
            if length > 0:  # text with no known words stays all zeros
                vectors[row] /= length
        return vectors


def make_lesson(doc_id: str, title: str, text: str, section: str = "Test section") -> dict:
    """A document shaped like the ones convert.py writes."""
    return {
        "doc_id": doc_id,
        "title": title,
        "section": section,
        "text": text,
        "source_url": f"https://example.com/{doc_id}",
    }


def make_engine(lessons: list[dict]) -> SearchEngine:
    """Chunk the lessons the way the real index does, embed them with ToyEmbedder, and return a search engine."""
    chunks = make_chunks(lessons)
    embedder = ToyEmbedder()
    embeddings = embedder.encode([c["search_text"] for c in chunks])
    return SearchEngine(chunks=chunks, embeddings=embeddings, embedder=embedder)
