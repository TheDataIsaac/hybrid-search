"""Answer a question from the retrieved lessons (the generation step of RAG)."""

import os
from pathlib import Path

from .paths import ROOT
from .retrieval.search import SearchEngine

MODEL = "gpt-5.6-luna"
OPENAI_TIMEOUT = 60.0
NO_COVERAGE_REPLY = "The lessons I searched do not cover this."

INSTRUCTIONS = """You answer a learner's question using only the numbered lesson excerpts provided.
- Use only the excerpts. If they answer only part of the question, answer that part and say what is missing.
- If they do not answer it at all, reply only with: The lessons I searched do not cover this.
- After each claim, give the number of the excerpt it came from, like [2].
- Be brief: a short paragraph or a few bullet points."""


def _parse_env_value(raw: str) -> str:
    """Strip quotes and inline # comments from a .env value."""
    value = raw.strip()
    if not value:
        return ""
    if value[0] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        return value[1:end] if end != -1 else value[1:]
    # Unquoted value: an inline comment starts at # preceded by whitespace (or at index 0).
    for index, ch in enumerate(value):
        if ch == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].strip()
    return value


def load_api_key(env_file: Path | None = None) -> str:
    """Read OPENAI_API_KEY from the environment, or from a .env file in the project folder."""
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    path = env_file if env_file is not None else ROOT / ".env"
    if not key and path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENAI_API_KEY":
                key = _parse_env_value(value)
                if key:
                    break
    if not key:
        raise SystemExit("Set OPENAI_API_KEY, either as an environment variable or in a .env file in the project folder.")
    return key


def answer(
    question: str,
    engine: SearchEngine,
    top_k: int = 4,
    mode: str = "hybrid",
    client=None,
) -> tuple[str, list[dict]]:
    """Search, then ask the model to answer from the results. Returns the answer and the lessons it was given."""
    sources = engine.search(question, top_k=top_k, mode=mode)
    if not sources:
        return NO_COVERAGE_REPLY, []
    excerpts = "\n\n".join(f"[{s['rank']}] {s['title']}\n{s['text']}" for s in sources)

    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=load_api_key(), timeout=OPENAI_TIMEOUT)
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": "none"},
        instructions=INSTRUCTIONS,
        input=f"Question: {question}\n\nExcerpts:\n{excerpts}",
    )
    return response.output_text, sources


def ask_command(question: str, top_k: int, mode: str = "hybrid"):
    text, sources = answer(question, SearchEngine(), top_k=top_k, mode=mode)
    print(text + "\n")
    for s in sources:
        print(f"[{s['rank']}] {s['title']}\n    {s['source_url']}")
