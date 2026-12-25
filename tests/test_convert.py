"""Tests for clean_text: HTML tags go, and code in the lessons stays exactly as written."""

import json

import pytest

from hybrid_search.ingest import convert as convert_module
from hybrid_search.ingest.convert import clean_text, keep_wanted_sections, parse_header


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
    assert clean_text("<tr><td>one</td><td>two &amp; three</td></tr>") == "one two & three"


def test_block_and_break_tags_separate_words_and_strip_comments():
    assert clean_text("array.<br>{ }") == "array.\n{ }"
    assert clean_text("<p>First paragraph.</p><p>Second paragraph.</p>") == "First paragraph.\nSecond paragraph."
    assert clean_text("<ul><li>alpha</li><li>beta</li></ul>") == "alpha\nbeta"
    assert clean_text("Visible<!-- hidden comment --> text") == "Visible text"


def test_parse_header_supports_crlf_special_keys_and_inner_quotes():
    raw = "---\r\ntitle: 'What is \"SQL\"'\r\ndashed-name: sql-intro\r\n---\r\n# --description--\r\nBody text.\r\n"
    header, body = parse_header(raw)
    assert header["title"] == 'What is "SQL"'
    assert header["dashed-name"] == "sql-intro"
    assert keep_wanted_sections(body).strip() == "Body text."


def test_convert_raises_runtime_error_on_odin_project_and_handles_empty_documents(monkeypatch, tmp_path):
    cache_dir = tmp_path / "cache"
    manifest_file = tmp_path / "manifest.json"
    docs_file = tmp_path / "documents.jsonl"

    monkeypatch.setattr(convert_module, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(convert_module, "MANIFEST_FILE", manifest_file)
    monkeypatch.setattr(convert_module, "DOCUMENTS_FILE", docs_file)
    monkeypatch.setattr(
        convert_module,
        "load_config",
        lambda: {"selection": {"min_chars": 10}, "source": {"language": "english"}},
    )

    # 1) Empty documents list completes without statistics.median crash.
    manifest_file.write_text(
        json.dumps({"commit": "abc123", "blocks_by_superblock": {"demo": ["missing-block"]}}),
        encoding="utf-8",
    )
    convert_module.convert()
    assert docs_file.read_text(encoding="utf-8") == ""

    # 2) Any Odin Project ("top-*") block raises an explicit RuntimeError (not assert).
    block_dir = cache_dir / "curriculum" / "structure" / "blocks"
    block_dir.mkdir(parents=True)
    (block_dir / "top-demo.json").write_text(json.dumps({"challengeOrder": [{"id": "l1"}]}), encoding="utf-8")
    challenge_dir = cache_dir / "curriculum" / "challenges" / "english" / "blocks" / "top-demo"
    challenge_dir.mkdir(parents=True)
    (challenge_dir / "l1.md").write_text(
        "---\ntitle: Odin Lesson\n---\n# --description--\nEnough lesson text to pass min_chars.\n",
        encoding="utf-8",
    )
    manifest_file.write_text(
        json.dumps({"commit": "abc123", "blocks_by_superblock": {"demo": ["top-demo"]}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Odin Project"):
        convert_module.convert()


def test_tags_are_still_removed_between_two_code_blocks():
    lesson = "```sql\na < 5\n```\n\n<kbd>Enter</kbd> runs `b > 3` <br>\n\n```sql\nc < 7\n```"
    assert clean_text(lesson) == "```sql\na < 5\n```\n\nEnter runs `b > 3`\n\n```sql\nc < 7\n```"
