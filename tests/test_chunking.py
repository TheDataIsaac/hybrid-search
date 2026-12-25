"""Tests for split_into_chunks: chunk size, where chunks break, and that no text is lost, repeated or reordered."""

import re

import pytest

from hybrid_search.retrieval.chunking import estimate_tokens, split_into_chunks
from hybrid_search.retrieval.index import make_chunks


def sentence(number: int) -> str:
    return f"This is sentence number {number} and it is about forty five chars."


def test_empty_text_gives_no_chunks():
    assert split_into_chunks("") == []
    assert split_into_chunks("   \n\n  \n ") == []


def test_short_text_is_one_chunk():
    assert split_into_chunks("A short lesson.") == ["A short lesson."]


def test_small_paragraphs_are_glued_together():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    assert split_into_chunks(text) == ["First paragraph.\n\nSecond paragraph.\n\nThird paragraph."]


def test_a_new_chunk_starts_when_the_next_paragraph_would_not_fit():
    first = "a" * 60
    second = "b" * 60
    # 60 + 2 (the blank line) + 60 = 122 characters, which is more than 100.
    assert split_into_chunks(f"{first}\n\n{second}", max_chars=100) == [first, second]
    # With room for both, they share a chunk.
    assert split_into_chunks(f"{first}\n\n{second}", max_chars=122) == [f"{first}\n\n{second}"]


def test_no_chunk_is_longer_than_the_limit():
    paragraphs = [" ".join(sentence(n) for n in range(start, start + 12)) for start in range(0, 60, 12)]
    chunks = split_into_chunks("\n\n".join(paragraphs), max_chars=300)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_long_paragraphs_break_at_sentence_ends():
    paragraph = " ".join(sentence(n) for n in range(20))
    chunks = split_into_chunks(paragraph, max_chars=300)
    assert all(chunk.endswith(".") for chunk in chunks)


def test_chunks_do_not_overlap_and_keep_every_word_in_order():
    # The chunker has no overlap: each word lands in exactly one chunk, in the original order.
    paragraphs = [" ".join(sentence(n) for n in range(start, start + 7)) for start in range(0, 70, 7)]
    text = "\n\n".join(paragraphs)
    chunks = split_into_chunks(text, max_chars=250)
    assert " ".join(chunks).split() == text.split()


def test_one_enormous_sentence_is_cut_into_full_size_pieces():
    giant = "x" * 250
    assert split_into_chunks(giant, max_chars=100) == ["x" * 100, "x" * 100, "x" * 50]


def test_text_before_an_enormous_sentence_stays_in_front_of_it():
    # A short sentence followed by one longer than the limit (long code lines in lessons look like this).
    text = "Short intro. " + "y" * 250
    chunks = split_into_chunks(text, max_chars=100)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")
    assert chunks[0] == "Short intro."


def _has_balanced_fences(chunk: str) -> bool:
    fences = [line for line in chunk.splitlines() if re.match(r"^[ \t]*`{3,}", line)]
    return len(fences) % 2 == 0


def test_fenced_code_blocks_with_blank_lines_are_not_split():
    lesson = (
        "Define two helper functions:\n\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n\n\n"
        "def sub(a, b):\n"
        "    return a - b\n"
        "```\n\n"
        "Call either function with two numbers."
    )
    chunks = split_into_chunks(lesson, max_chars=120)
    assert len(chunks) >= 2
    assert all(_has_balanced_fences(c) for c in chunks)
    code_chunks = [c for c in chunks if "```python" in c]
    assert len(code_chunks) == 1
    assert "def add" in code_chunks[0] and "def sub" in code_chunks[0]


def test_oversized_fenced_code_block_splits_with_balanced_fences():
    body = "\n".join(f"value_{i} = compute_result({i}, {i + 1})" for i in range(25))
    lesson = f"```python\n{body}\n```"
    chunks = split_into_chunks(lesson, max_chars=180, max_tokens=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 180
        assert estimate_tokens(chunk) <= 100
        assert chunk.startswith("```python\n")
        assert chunk.endswith("\n```")
        assert _has_balanced_fences(chunk)


def test_token_budget_and_prefix_headroom_are_respected():
    # Dense punctuation/code hits the token budget well before max_chars=900.
    dense_code = " ".join(f"arr[{i}] = (x_{i} + y_{i}) * 2;" for i in range(40))
    chunks = split_into_chunks(dense_code, max_chars=900, max_tokens=60)
    assert len(chunks) > 1
    assert all(estimate_tokens(c) <= 60 for c in chunks)

    # Custom token_counter works in both split_into_chunks and make_chunks (with prefix headroom).
    def word_count(s: str) -> int:
        return len(s.split())

    doc = {
        "doc_id": "d1",
        "title": "A Long Lesson Title About SQL Joins",
        "section": "Relational Databases",
        "source_url": "https://example.com/d1",
        "text": " ".join(f"word{i}." for i in range(40)),
    }
    indexed = make_chunks([doc], max_chars=900, max_tokens=20, token_counter=word_count)
    assert len(indexed) > 1
    assert all(word_count(c["search_text"]) <= 20 for c in indexed)


@pytest.mark.parametrize("bad_limit", [0, -10])
def test_non_positive_chunk_limits_raise_value_error(bad_limit):
    with pytest.raises(ValueError, match="max_chars"):
        split_into_chunks("Some lesson text.", max_chars=bad_limit)
    with pytest.raises(ValueError, match="max_tokens"):
        split_into_chunks("Some lesson text.", max_tokens=bad_limit)
