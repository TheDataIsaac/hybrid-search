"""Clean each lesson file into a document (title, text, source link) and write data/documents.jsonl."""

import html
import json
import re
import statistics

from ..paths import CACHE_DIR, DOCUMENTS_FILE, MANIFEST_FILE
from .fetch import load_config

# The parts of a lesson file we keep.
KEEP_SECTIONS = {"description", "instructions"}

# Code in a lesson: a fenced block (between lines of ```) or an inline span (between single backticks).
CODE = re.compile(r"(^[ \t]*```.*?^[ \t]*```[ \t]*$|`[^`\n]+`)", flags=re.DOTALL | re.MULTILINE)
HTML_COMMENT = re.compile(r"<!--.*?-->", flags=re.DOTALL)
HTML_BREAK = re.compile(r"<(?:br\s*/?|/(?:p|li|tr|div))>", flags=re.IGNORECASE)
HTML_CELL = re.compile(r"</(?:td|th)>[ \t]*", flags=re.IGNORECASE)
# A tag has a letter straight after "<" or "</", so "a < 5" is not a tag.
HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")


def parse_header(text: str):
    """Split a lesson file into (header fields, body). The header sits between two lines of '---'."""
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)$", text, flags=re.DOTALL)
    if not match:
        return {}, text
    header = {}
    lines = match.group(1).splitlines()
    for number, line in enumerate(lines):
        field = re.match(r"^([A-Za-z][A-Za-z0-9_-]*):\s*(.*)$", line)  # top-level lines only
        if not field:
            continue
        value = field.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if value in (">", ">-", "|", "|-"):
            # A long value wrapped onto the next indented lines. Join them with spaces.
            wrapped = []
            for following in lines[number + 1 :]:
                if not following.startswith((" ", "\t")):
                    break
                wrapped.append(following.strip())
            value = " ".join(wrapped)
        header[field.group(1)] = value
    return header, match.group(2)


def keep_wanted_sections(body: str) -> str:
    """Return only the description and instructions parts. Section titles look like '# --description--'."""
    parts = re.split(r"(?m)^# --([a-z-]+)--[ \t]*\r?$", body)
    kept = [parts[i + 1] for i in range(1, len(parts) - 1, 2) if parts[i] in KEEP_SECTIONS]
    return "\n\n".join(kept)


def clean_text(text: str) -> str:
    """Remove HTML tags and editor markers, and tidy the whitespace. HTML is only cleaned outside code."""
    parts = CODE.split(text)  # prose and code take turns: prose at 0, 2, 4..., code at 1, 3, 5...
    for i in range(0, len(parts), 2):
        prose = HTML_COMMENT.sub("", parts[i])
        prose = HTML_BREAK.sub("\n", prose)
        prose = HTML_CELL.sub(" ", prose)
        prose = HTML_TAG.sub("", prose)
        parts[i] = html.unescape(prose).replace("\\-", "-")
    text = "".join(parts)
    text = re.sub(r"--fcc-editable-region--", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pretty(block_name: str) -> str:
    """'lecture-working-with-relational-databases' becomes 'Lecture working with relational databases'."""
    words = block_name.replace("-", " ")
    return words[:1].upper() + words[1:]


def load_documents() -> list[dict]:
    if not DOCUMENTS_FILE.exists():
        raise SystemExit("No documents yet. Run:  python -m hybrid_search fetch   then   python -m hybrid_search convert")
    return [json.loads(line) for line in DOCUMENTS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def convert():
    config = load_config()
    min_chars = config["selection"]["min_chars"]
    language = config["source"]["language"]
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    commit = manifest["commit"]

    documents, too_short, missing, seen = [], 0, 0, set()
    for superblock, blocks in manifest["blocks_by_superblock"].items():
        for block in blocks:
            order_file = CACHE_DIR / "curriculum" / "structure" / "blocks" / f"{block}.json"
            if not order_file.exists():
                continue
            lesson_ids = [item["id"] for item in json.loads(order_file.read_text(encoding="utf-8"))["challengeOrder"]]
            for lesson_id in lesson_ids:
                path = CACHE_DIR / "curriculum" / "challenges" / language / "blocks" / block / f"{lesson_id}.md"
                if not path.exists():
                    missing += 1
                    continue
                header, body = parse_header(path.read_text(encoding="utf-8"))
                text = clean_text(keep_wanted_sections(body))
                if len(text) < min_chars:
                    too_short += 1
                    continue
                if lesson_id in seen:  # the same lesson can sit in two certifications
                    continue
                seen.add(lesson_id)
                documents.append(
                    {
                        "doc_id": lesson_id,
                        "title": header.get("title", lesson_id),
                        "superblock": superblock,
                        "block": block,
                        "section": pretty(block),
                        "text": text,
                        "source_url": (
                            f"https://github.com/freeCodeCamp/freeCodeCamp/blob/{commit}/"
                            f"curriculum/challenges/{language}/blocks/{block}/{lesson_id}.md"
                        ),
                    }
                )

    # Blocks from The Odin Project have a different license. None may get through.
    if any(d["block"].startswith("top-") for d in documents):
        raise RuntimeError("Odin Project material found")

    DOCUMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(d, ensure_ascii=False) for d in documents)
    DOCUMENTS_FILE.write_text(content + ("\n" if content else ""), encoding="utf-8")

    sizes = [len(d["text"]) for d in documents]
    print(f"Wrote {len(documents)} documents to {DOCUMENTS_FILE}")
    print(f"Skipped {too_short} lessons with fewer than {min_chars} characters, {missing} listed lessons with no file")
    for superblock in manifest["blocks_by_superblock"]:
        count = sum(1 for d in documents if d["superblock"] == superblock)
        print(f"  {superblock}: {count} documents")
    if sizes:
        print(f"Characters per document: median {int(statistics.median(sizes))}, longest {max(sizes)}, total {sum(sizes)}")


if __name__ == "__main__":
    convert()
