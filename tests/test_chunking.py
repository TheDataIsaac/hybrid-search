"""Tests for split_into_chunks: chunk size, where chunks break, and that no text is lost, repeated or reordered."""

from hybrid_search.retrieval.chunking import split_into_chunks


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
