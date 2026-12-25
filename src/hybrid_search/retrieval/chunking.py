"""Split lesson text into fence-safe chunks that fit MiniLM's 256-token window."""

import math
import re
from collections.abc import Callable

MAX_CHARS = 900
# MiniLM silently truncates past 256 WordPiece tokens. Leaving headroom covers the
# title+section prefix added in index.py, [CLS]/[SEP], and conservative estimator error.
MAX_TOKENS = 210

_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def estimate_tokens(text: str) -> int:
    """Fast offline heuristic approximating WordPiece token counts without loading a tokenizer.

    Splits punctuation and underscores into separate tokens and adds extra pieces for long words
    or long digit runs. Useful for offline tests and quick chunking; build_index passes
    Embedder.count_tokens() for exact compliance with the embedding model's 256-token limit.
    """
    tokens = 0
    for piece in re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]", text):
        if piece[0].isdigit():
            tokens += 1 if len(piece) <= 3 else math.ceil(len(piece) / 2)
        else:
            tokens += 1 if len(piece) <= 6 else math.ceil(len(piece) / 4)
    return tokens


def _split_blocks(text: str) -> list[tuple[str, bool]]:
    """Split text into (block, is_fenced) pairs without breaking inside fenced code blocks."""
    blocks: list[tuple[str, bool]] = []
    buffer: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        if not fence_char:
            open_match = _FENCE_OPEN.match(line)
            if open_match:
                if buffer:
                    blocks.append(("\n".join(buffer).strip(), False))
                    buffer = []
                fence_str = open_match.group(1)
                fence_char, fence_len = fence_str[0], len(fence_str)
                buffer = [line]
            elif not line.strip():
                if buffer:
                    blocks.append(("\n".join(buffer).strip(), False))
                    buffer = []
            else:
                buffer.append(line)
        else:
            buffer.append(line)
            stripped = line.strip()
            if len(stripped) >= fence_len and set(stripped) == {fence_char} and len(buffer) > 1:
                blocks.append(("\n".join(buffer).strip(), True))
                buffer = []
                fence_char, fence_len = "", 0

    if buffer:
        blocks.append(("\n".join(buffer).strip(), bool(fence_char)))
    return [(block, is_fenced) for block, is_fenced in blocks if block]


def _largest_fitting_cut(text: str, max_chars: int, fits: Callable[[str], bool], prefer_space: bool) -> int:
    """Return the largest prefix length >= 1 of text that satisfies fits()."""
    high = min(len(text), max_chars)
    if fits(text[:high]):
        cut = high
    else:
        low = 1
        while low < high:
            mid = (low + high + 1) // 2
            if fits(text[:mid]):
                low = mid
            else:
                high = mid - 1
        cut = low
    if prefer_space and cut < len(text) and not text[cut].isspace():
        space = text.rfind(" ", 0, cut)
        if space > 0:
            return space
    return max(1, cut)


def _split_fenced_block(block: str, max_chars: int, fits: Callable[[str], bool]) -> list[str]:
    """Split an oversized fenced code block at line boundaries while keeping every fence balanced."""
    lines = block.splitlines()
    open_fence = lines[0]
    fence_match = _FENCE_OPEN.match(open_fence)
    fence_marker = fence_match.group(1) if fence_match else "```"
    stripped_last = lines[-1].strip() if len(lines) > 1 else ""
    has_closing = len(lines) > 1 and len(stripped_last) >= len(fence_marker) and set(stripped_last) == {fence_marker[0]}
    close_fence = lines[-1] if has_closing else fence_marker
    body_lines = lines[1:-1] if has_closing else lines[1:]

    def wrap(chunk_lines: list[str]) -> str:
        return "\n".join([open_fence, *chunk_lines, close_fence])

    # Guard against adversarial tiny budgets where even empty fences do not fit.
    if not fits(wrap([])):
        pieces = []
        rest = block
        while rest:
            cut = _largest_fitting_cut(rest, max_chars, fits, prefer_space=False)
            pieces.append(rest[:cut])
            rest = rest[cut:]
        return pieces

    pieces: list[str] = []
    current_lines: list[str] = []
    for line in body_lines:
        if current_lines and fits(wrap([*current_lines, line])):
            current_lines.append(line)
            continue
        if current_lines:
            pieces.append(wrap(current_lines))
            current_lines = []
        if fits(wrap([line])):
            current_lines = [line]
            continue
        # A single code line is longer than the chunk limit: slice it while keeping fences balanced.
        rest = line
        while rest:
            cut = _largest_fitting_cut(rest, max_chars, lambda s: fits(wrap([s])), prefer_space=False)
            pieces.append(wrap([rest[:cut]]))
            rest = rest[cut:]
    if current_lines:
        pieces.append(wrap(current_lines))
    return pieces or [wrap([])]


def _split_prose_block(paragraph: str, max_chars: int, fits: Callable[[str], bool]) -> list[str]:
    """Split an oversized prose paragraph at sentence boundaries, cutting giant sentences if needed."""
    pieces: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while sentence and not fits(sentence):
            if current:  # save the sentences before it first, so the text stays in order
                pieces.append(current)
                current = ""
            cut = _largest_fitting_cut(sentence, max_chars, fits, prefer_space=True)
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip() if cut < len(sentence) and sentence[cut].isspace() else sentence[cut:]
        if not sentence:
            continue
        candidate = f"{current} {sentence}" if current else sentence
        if current and not fits(candidate):
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def split_into_chunks(
    text: str,
    max_chars: int = MAX_CHARS,
    max_tokens: int | None = MAX_TOKENS,
    token_counter: Callable[[str], int] | None = None,
) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    count_tokens = token_counter or estimate_tokens

    def fits(candidate: str) -> bool:
        if len(candidate) > max_chars:
            return False
        if max_tokens is not None and count_tokens(candidate) > max_tokens:
            return False
        return True

    # Keep fenced code blocks intact when possible, and cut oversized blocks safely.
    pieces: list[str] = []
    for block, is_fenced in _split_blocks(text):
        if fits(block):
            pieces.append(block)
        elif is_fenced:
            pieces.extend(_split_fenced_block(block, max_chars, fits))
        else:
            pieces.extend(_split_prose_block(block, max_chars, fits))

    # Glue small pieces together until a chunk is nearly full.
    chunks, current = [], ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if current and not fits(candidate):
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
