"""Tests for clean_text: HTML tags go, and code in the lessons stays exactly as written."""

import pytest

from hybrid_search.ingest.convert import clean_text


@pytest.mark.parametrize(
    "code",
    [
        "SELECT * FROM t WHERE a < 5 AND b > 3;",
        'if age < 0:\n    raise ValueError("Age cannot be negative")\nif amount > balance:\n    print("Too much")',
        "git switch <branch-name>",
        "print(type(5))  # <class 'int'>",
        'page = "<td>&lt;b&gt;</td>"',
    ],
)
def test_fenced_code_is_kept_exactly(code):
    lesson = f"Look at this:\n\n```\n{code}\n```\n\nThat was the example."
    assert clean_text(lesson) == lesson


def test_inline_code_is_kept_exactly():
    lesson = "Use `WHERE a < 5 AND b > 3`, then `git switch <branch-name>`."
    assert clean_text(lesson) == lesson


def test_comparison_outside_code_is_kept():
    assert clean_text("Keep rows WHERE a < 5 AND b > 3.") == "Keep rows WHERE a < 5 AND b > 3."


def test_html_tags_are_removed_and_their_text_is_kept():
    assert clean_text("Press <kbd>Ctrl</kbd> + <kbd>C</kbd>.") == "Press Ctrl + C."
    assert clean_text('See <a href="https://example.com" target="_blank">the docs</a>.') == "See the docs."
    assert clean_text('Before <img src="x.png" alt="A chart"> after') == "Before  after"
    assert clean_text("<tr><td>one</td><td>two &amp; three</td></tr>") == "onetwo & three"


def test_tags_are_still_removed_between_two_code_blocks():
    lesson = "```sql\na < 5\n```\n\n<kbd>Enter</kbd> runs `b > 3` <br>\n\n```sql\nc < 7\n```"
    assert clean_text(lesson) == "```sql\na < 5\n```\n\nEnter runs `b > 3`\n\n```sql\nc < 7\n```"
