"""Score the three search modes on real lessons: the six questions from notebooks/try_it.ipynb.

Runs offline on the built index (python -m hybrid_search index). No API key is needed.
Six questions are far too few to pick a winner; this keeps the README numbers reproducible.

    python scripts/eval_real_questions.py
"""

from hybrid_search.ingest.convert import load_documents
from hybrid_search.retrieval.search import SearchEngine

# (question, title of the lesson that should come back). Same list as step 4 of the notebook.
QUESTIONS = [
    ("how do I combine rows from two tables in SQL", "What Are the Different Ways to Join Tables?"),
    (
        "stop users from sneaking malicious commands into my database queries",
        "What Is SQL Injection, and What Are Some Ways to Prevent It?",
    ),
    (
        "two people changed the same line of a file and git won't merge it",
        "What Are Merge Conflicts, and How Can You Resolve Them?",
    ),
    (
        "get the index and the value at the same time while looping",
        "What Are the Enumerate and Zip Functions and How Do They Work?",
    ),
    ("keep my program running when something goes wrong", "How Does Exception Handling Work?"),
    ("draw one bar for every number in my data", "Create a Bar for Each Data Point in the Set"),
]


def main() -> None:
    engine = SearchEngine()
    lesson_id = {lesson["title"]: lesson["doc_id"] for lesson in load_documents()}

    print("| Mode | MRR@10 | Recall@3 | Place of the right lesson per question |")
    print("| --- | --- | --- | --- |")
    for mode in ["bm25", "dense", "hybrid"]:
        places = []
        for question, expected in QUESTIONS:
            results = engine.search(question, top_k=10, mode=mode)
            places.append(next((r["rank"] for r in results if r["doc_id"] == lesson_id[expected]), None))
        mrr = sum(1 / place for place in places if place) / len(places)
        recall = sum(1 for place in places if place and place <= 3) / len(places)
        shown = ", ".join(str(place) if place else "-" for place in places)
        print(f"| {mode} | {mrr:.2f} | {recall:.2f} | {shown} |")


if __name__ == "__main__":
    main()
