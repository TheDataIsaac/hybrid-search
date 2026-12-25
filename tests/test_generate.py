"""Offline tests for generate.py (.env parsing, empty-source short-circuit, mode forwarding) and CLI."""

from types import SimpleNamespace

import pytest
from helpers import make_engine, make_lesson

from hybrid_search import __main__ as cli
from hybrid_search.generate import NO_COVERAGE_REPLY, answer, load_api_key


def test_load_api_key_parses_export_quotes_and_inline_comments(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"

    env_file.write_text("# OPENAI_API_KEY=sk-commented\nexport OPENAI_API_KEY=sk-from-export # dev\n", encoding="utf-8")
    assert load_api_key(env_file=env_file) == "sk-from-export"

    env_file.write_text('OPENAI_API_KEY="sk-quoted#keep" # trailing comment\n', encoding="utf-8")
    assert load_api_key(env_file=env_file) == "sk-quoted#keep"

    env_file.write_text("OPENAI_API_KEY=   \n", encoding="utf-8")
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        load_api_key(env_file=env_file)


def test_answer_short_circuits_without_calling_openai_when_sources_are_empty(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    engine = make_engine([make_lesson("sql", "SQL Joins", "Use INNER JOIN to combine tables.")])

    class NeverCalledClient:
        @property
        def responses(self):
            raise AssertionError("OpenAI must not be called when search returns no sources")

    text, sources = answer("matplotlib histogram", engine, top_k=3, mode="bm25", client=NeverCalledClient())
    assert text == NO_COVERAGE_REPLY
    assert sources == []


def test_answer_forwards_mode_and_passes_numbered_excerpts():
    engine = make_engine(
        [
            make_lesson("sql", "SQL Joins", "Use INNER JOIN to combine tables."),
            make_lesson("git", "Git Branches", "Use git switch to change branches."),
        ]
    )
    captured = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output_text="Use INNER JOIN [1].")

    fake_client = SimpleNamespace(responses=FakeResponses())
    text, sources = answer("INNER JOIN", engine, top_k=1, mode="bm25", client=fake_client)
    assert text == "Use INNER JOIN [1]."
    assert [s["doc_id"] for s in sources] == ["sql"]
    assert sources[0]["dense_place"] is None
    assert "[1] SQL Joins" in captured["input"]


def test_cli_ask_exposes_mode_flag(monkeypatch):
    called = {}
    monkeypatch.setattr("hybrid_search.generate.ask_command", lambda q, top, mode: called.update(q=q, top=top, mode=mode))
    monkeypatch.setattr("sys.argv", ["hybrid_search", "ask", "what is WHERE", "--top", "3", "--mode", "bm25"])
    cli.main()
    assert called == {"q": "what is WHERE", "top": 3, "mode": "bm25"}
