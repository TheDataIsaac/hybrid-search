"""Answer a question from the retrieved lessons (the generation step of RAG)."""

import os

from openai import OpenAI

from .paths import ROOT
from .retrieval.search import SearchEngine

MODEL = "gpt-5.6-luna"

INSTRUCTIONS = """You answer a learner's question using only the numbered lesson excerpts provided.
- Use only the excerpts. If they answer only part of the question, answer that part and say what is missing.
- If they do not answer it at all, reply only with: The lessons I searched do not cover this.
- After each claim, give the number of the excerpt it came from, like [2].
- Be brief: a short paragraph or a few bullet points."""


def load_api_key() -> str:
    """Read OPENAI_API_KEY from the environment, or from a .env file in the project folder."""
    key = os.environ.get("OPENAI_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENAI_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("Set OPENAI_API_KEY, either as an environment variable or in a .env file in the project folder.")
    return key


def answer(question: str, engine: SearchEngine, top_k: int = 4) -> tuple[str, list[dict]]:
    """Search, then ask the model to answer from the results. Returns the answer and the lessons it was given."""
    sources = engine.search(question, top_k=top_k, mode="hybrid")
    excerpts = "\n\n".join(f"[{s['rank']}] {s['title']}\n{s['text']}" for s in sources)

    client = OpenAI(api_key=load_api_key())
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": "none"},
        instructions=INSTRUCTIONS,
        input=f"Question: {question}\n\nExcerpts:\n{excerpts}",
    )
    return response.output_text, sources


def ask_command(question: str, top_k: int):
    text, sources = answer(question, SearchEngine(), top_k)
    print(text + "\n")
    for s in sources:
        print(f"[{s['rank']}] {s['title']}\n    {s['source_url']}")
