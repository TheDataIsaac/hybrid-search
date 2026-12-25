"""Tests for the BM25 keyword scorer and its tokenizer."""

import math

import pytest

from hybrid_search.retrieval.bm25 import BM25, tokenize


def test_tokenize_lowercases_drops_stopwords_and_simple_plurals():
    assert tokenize("How do I JOIN the Tables?") == ["join", "table"]


def test_tokenize_keeps_words_that_only_look_plural():
    # "class" ends in "ss" and "bus" is too short, so neither loses its "s".
    assert tokenize("class bus") == ["class", "bus"]


def test_tokenize_of_only_stopwords_is_empty():
    assert tokenize("what is the") == []


def test_score_matches_the_formula_by_hand():
    # Two chunks of two words each, so every length factor is 1.
    # "join" is in 1 of 2 chunks: idf = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln(2).
    # It appears once: tf part = 1 * (1.5 + 1) / (1 + 1.5 * 1) = 1. So the score is ln(2).
    bm25 = BM25(["sql join", "python list"])
    scores = bm25.scores("join")
    assert scores[0] == pytest.approx(math.log(2))
    assert scores[1] == 0


def test_chunks_without_any_query_word_score_zero():
    bm25 = BM25(["git branch", "python list", "sql join"])
    assert list(bm25.scores("matplotlib chart")) == [0, 0, 0]


def test_rare_words_count_for_more_than_common_words():
    bm25 = BM25(["sql join", "sql having", "sql select", "sql insert"])
    # "having" is in one chunk, "sql" is in all four, so matching "having" is worth more.
    scores = bm25.scores("sql having")
    assert scores.argmax() == 1
    assert scores[1] > scores[0]


def test_repeating_a_word_helps_less_and_less():
    bm25 = BM25(["join " * 1 + "filler", "join " * 10 + "filler", "other words"])
    one, ten = bm25.scores("join")[:2]
    assert ten > one
    assert ten < 3 * one  # saturation: ten mentions score far less than ten times one mention


def test_shorter_chunks_score_higher_for_the_same_count():
    short = "join tables"
    long = "join tables " + " ".join(f"word{n}" for n in range(30))
    bm25 = BM25([short, long, "unrelated text"])
    scores = bm25.scores("join")
    assert scores[0] > scores[1]


def test_a_repeated_query_word_is_only_counted_once():
    bm25 = BM25(["sql join", "python list"])
    assert bm25.scores("join join join")[0] == pytest.approx(bm25.scores("join")[0])


def test_empty_query_and_empty_corpus():
    assert list(BM25(["sql join"]).scores("")) == [0]
    assert len(BM25([]).scores("join")) == 0


def test_tokenize_keeps_keywords_written_in_capitals_or_backticks():
    # WHERE, FROM, AS and `if` are stopwords in prose, but keywords in SQL and Python lessons.
    assert tokenize("SELECT name FROM users WHERE age > 5") == ["select", "name", "from", "user", "where", "age", "5"]
    assert tokenize("WITH totals AS (...)") == ["with", "total", "as"]
    assert tokenize("Use `if` and `for` to branch") == ["use", "if", "for", "branch"]
    # A kept stopword is not made singular: "this" stays "this".
    assert tokenize("`this`") == ["this"]
    # A single capital letter ("I", "A") is still dropped, and so is "where" in a normal sentence.
    assert tokenize("I want to know where the file is") == ["want", "know", "file"]


def test_query_for_a_sql_keyword_finds_the_lesson():
    bm25 = BM25(["Filter rows with the WHERE clause", "Sort rows with ORDER BY", "Group rows with GROUP BY"])
    scores = bm25.scores("WHERE")
    assert scores[0] > 0
    assert list(scores[1:]) == [0, 0]


def test_a_fence_cut_off_by_chunking_does_not_turn_prose_into_code():
    # A chunk can end one code block and start another. The prose between the two fences must
    # stay prose, so its stopwords are still dropped.
    chunk = "x = 1\n```\nThe JOIN is how you combine all the tables.\n```sql\nSELECT 1"
    assert tokenize(chunk) == ["x", "1", "join", "combine", "table", "sql", "select", "1"]


def test_technical_terms_and_regular_plurals_tokenize_cleanly():
    preserved = [
        "pandas",
        "postgres",
        "status",
        "analysis",
        "axis",
        "alias",
        "series",
        "class",
        "bus",
        "https",
        "aws",
        "js",
        "ts",
        "css",
        "saas",
        "redis",
        "kubernetes",
        "focus",
        "process",
    ]
    assert tokenize(" ".join(preserved)) == preserved

    matching_pairs = [
        ("size", "sizes"),
        ("cache", "caches"),
        ("schema", "schemas"),
        ("lambda", "lambdas"),
        ("comma", "commas"),
        ("api", "apis"),
        ("video", "videos"),
        ("repo", "repos"),
        ("optimize", "optimizes"),
        ("movie", "movies"),
        ("cookie", "cookies"),
        ("branch", "branches"),
        ("match", "matches"),
        ("query", "queries"),
        ("class", "classes"),
        ("process", "processes"),
        ("box", "boxes"),
        ("hash", "hashes"),
    ]
    for singular, plural in matching_pairs:
        assert tokenize(plural) == tokenize(singular), (singular, plural)
