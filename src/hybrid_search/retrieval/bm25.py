"""BM25 keyword scoring."""

import math
import re
from collections import Counter

import numpy as np

# Words that carry no topic. Without removing them, "the" would match almost every chunk.
STOPWORDS = set(
    """a about after all also am an and any are as at be been but by can could did do does for from
had has have how i if in into is it its just me my of on or our so than that the their them then there these they
this to was we were what when where which who why will with would you your""".split()
)

# Technical and Latin-origin terms ending in "s" that are not regular English plurals.
# ("class", "process" and "css" end in "ss"; "bus", "aws", "js" and "ts" have length <= 3;
# "this" is in STOPWORDS — all are preserved automatically alongside this list.)
NON_PLURALS = {
    "pandas",
    "postgres",
    "status",
    "analysis",
    "axis",
    "alias",
    "series",
    "species",
    "basis",
    "https",
    "saas",
    "redis",
    "kubernetes",
    "focus",
    "modulus",
    "corpus",
    "radius",
    "canvas",
    "macos",
    "bios",
    "devops",
    "news",
}

# Plurals formed from "-ie" + "s" rather than "-y" -> "-ies", so they only drop the trailing "s".
IE_PLURALS = {"movies", "cookies", "calories", "zombies", "rookies", "brownies", "selfies"}

# Inline code in single backticks on one line, like `if`. Fenced ``` blocks are left out on purpose:
# chunks can cut a block in half, and a lone fence would pair with the wrong one across prose.
INLINE_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def _singular(word: str) -> str:
    """Turn regular English plurals into singulars without mangling technical terms."""
    if len(word) <= 3 or word in NON_PLURALS or word in STOPWORDS or word.endswith("ss"):
        return word
    if word in IE_PLURALS:
        return word[:-1]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "nches", "tches", "shes", "xes")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, drop stopwords, and turn regular plurals into singulars.

    In SQL and Python lessons, WHERE, FROM and `if` are keywords people search for, so a stopword
    is kept when it is written in capitals or inside backticks. "where is the file" still drops it.
    """
    text = INLINE_CODE.sub(lambda match: match.group(1).upper(), text)  # treat code like capitals
    cleaned = []
    for original in re.findall(r"[A-Za-z0-9]+", text):
        word = original.lower()
        written_as_keyword = len(original) > 1 and original.isupper()
        if word in STOPWORDS and not written_as_keyword:
            continue
        cleaned.append(_singular(word))
    return cleaned


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.size = len(documents)
        self.lengths = np.zeros(self.size)
        self.postings: dict[str, list[tuple[int, int]]] = {}  # word -> [(chunk number, times it appears)]
        for number, text in enumerate(documents):
            counts = Counter(tokenize(text))
            self.lengths[number] = sum(counts.values())
            for word, count in counts.items():
                self.postings.setdefault(word, []).append((number, count))
        self.average_length = self.lengths.mean() if self.size else 0.0

    def scores(self, query: str) -> np.ndarray:
        """One score per chunk. Zero means none of the query words appear in it."""
        result = np.zeros(self.size)
        for word in set(tokenize(query)):
            postings = self.postings.get(word)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (self.size - df + 0.5) / (df + 0.5))
            for number, count in postings:
                length_factor = 1 - self.b + self.b * self.lengths[number] / self.average_length
                result[number] += idf * count * (self.k1 + 1) / (count + self.k1 * length_factor)
        return result
