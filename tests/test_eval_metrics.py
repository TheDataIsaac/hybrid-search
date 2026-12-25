"""A unit test of the merge on synthetic data: hybrid search should cover the blind spot of each method alone.

This is not a benchmark. The lessons and questions below are made up for this test, and meaning search uses
ToyEmbedder, not the real model. So the numbers check that the search and the merge behave as designed. They say
nothing about how well the real system does on freeCodeCamp's lessons (scripts/eval_real_questions.py asks it real
questions). Nothing here is random, so every run gives the same numbers.

The questions are of two kinds, because each search method has a typical blind spot:
- worded differently from the lesson ("put two tables together" for a lesson about joins): keyword search misses;
- naming an exact command ("git stash", "HAVING"): meaning search confuses lessons on similar topics.

Run  uv run pytest tests/test_eval_metrics.py -s  to print the table.
"""

import pytest
from helpers import make_engine, make_lesson

LESSONS = [
    make_lesson("sql-join", "Joining tables", "An INNER JOIN returns the rows that match in both tables, using ON."),
    make_lesson("sql-where", "Filtering rows with WHERE", "WHERE keeps only the rows that pass a test, before any grouping."),
    make_lesson("sql-having", "Filtering groups with HAVING", "HAVING keeps only the groups whose totals pass a test."),
    make_lesson("sql-group", "Grouping rows", "GROUP BY puts rows into groups so you can work out a sum or count for each."),
    make_lesson("git-branch", "Branches", "A branch is a separate line of work. Make one with git branch, move with git switch."),
    make_lesson("git-revert", "Undoing a commit", "git revert adds a new commit that undoes an earlier one, so history is kept."),
    make_lesson("git-stash", "Saving work for later", "git stash puts unsaved changes aside so you can switch branches cleanly."),
    make_lesson("py-list", "Lists", "A list keeps items in order. append adds an item to the end and pop removes one."),
    make_lesson("py-dict", "Dictionaries", "A dictionary stores pairs: each key points to one value you can look up."),
    make_lesson("py-csv", "Reading CSV files", "pandas.read_csv loads a CSV file into a DataFrame you can work with."),
    make_lesson("chart-bar", "Bar charts", "A bar chart compares amounts across categories. Matplotlib draws one with bar."),
    make_lesson("psql", "Using psql", "psql is the terminal program for Postgres. Type \\d to see the tables in a database."),
]

# (question, the lesson that answers it)
QUESTIONS = [
    # Worded differently from the lesson.
    ("how do I put two tables together", "sql-join"),
    ("how can I reverse a mistake I already saved", "git-revert"),
    ("draw a picture comparing amounts", "chart-bar"),
    ("open a spreadsheet in python", "py-csv"),
    # Naming an exact command or keyword.
    ("git stash", "git-stash"),
    ("when should I use HAVING", "sql-having"),
    ("what does pop do", "py-list"),
    ("how do I use psql", "psql"),
    # Easy for both.
    ("git branch", "git-branch"),
    ("dictionary key and value", "py-dict"),
]

MODES = ["bm25", "dense", "hybrid"]
K = 3


def reciprocal_rank(ranked_ids: list[str], relevant_id: str) -> float:
    """1 if the right lesson is first, 1/2 if second, and so on. 0 if it is missing."""
    if relevant_id in ranked_ids:
        return 1 / (ranked_ids.index(relevant_id) + 1)
    return 0.0


def recall_at_k(ranked_ids: list[str], relevant_id: str, k: int) -> float:
    """1 if the right lesson is in the top k results, else 0. (Each question here has one right lesson.)"""
    return 1.0 if relevant_id in ranked_ids[:k] else 0.0


def evaluate(mode: str) -> dict:
    engine = make_engine(LESSONS)
    reciprocal_ranks, recalls = [], []
    for question, relevant_id in QUESTIONS:
        ranked_ids = [r["doc_id"] for r in engine.search(question, top_k=K, mode=mode)]
        reciprocal_ranks.append(reciprocal_rank(ranked_ids, relevant_id))
        recalls.append(recall_at_k(ranked_ids, relevant_id, K))
    return {
        "mrr": sum(reciprocal_ranks) / len(QUESTIONS),
        "recall": sum(recalls) / len(QUESTIONS),
    }


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], "a") == 1
    assert reciprocal_rank(["a", "b", "c"], "c") == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], "z") == 0
    assert reciprocal_rank([], "a") == 0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], "c", k=3) == 1
    assert recall_at_k(["a", "b", "c"], "c", k=2) == 0
    assert recall_at_k([], "a", k=3) == 0


def test_hybrid_beats_each_method_alone():
    results = {mode: evaluate(mode) for mode in MODES}

    print(f"\n{'mode':<8} MRR@{K}  Recall@{K}")
    for mode, scores in results.items():
        print(f"{mode:<8} {scores['mrr']:.2f}    {scores['recall']:.2f}")

    for single in ("bm25", "dense"):
        assert results["hybrid"]["mrr"] > results[single]["mrr"]
        assert results["hybrid"]["recall"] >= results[single]["recall"]
