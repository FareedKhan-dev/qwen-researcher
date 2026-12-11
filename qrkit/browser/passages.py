"""qrkit/browser/passages.py: cut a page into passages and rank them for a search, without a model.

Used where a whole page does not fit: the reader gets the start of a long page and its best passages. The ranking
is BM25, with word weights counted over every tenth page of the library (`scripts/word_counts.py`).
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

from .. import config

COUNTS = config.RUNS / "data" / "word_counts.json.gz"
_WORD = re.compile(r"\w+", re.UNICODE)
_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
STOP = frozenset(
    "a an and are as at be but by for from had has have he her his in is it its of on or she that the their they this to "
    "was were which who whose with what when where how did does do not no than then there these those into over under "
    "after before".split())


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def content_words(text: str) -> set[str]:
    """The words of a search or a question that carry its meaning."""
    return {w for w in words(text) if w not in STOP}


def passages(body: str, size: int) -> list[str]:
    """The page as passages of about `size` words, cut at line and sentence ends where it can be."""
    out, cur, n = [], [], 0
    for part in (p for p in _BREAK.split(body) if p.strip()):
        ws = part.split()
        if len(ws) > size:  # a table or a list without stops is longer than a passage: cut it by words
            if cur:
                out.append(" ".join(cur))
                cur, n = [], 0
            out.extend(" ".join(ws[i:i + size]) for i in range(0, len(ws), size))
            continue
        if cur and n + len(ws) > size:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(part)
        n += len(ws)
    if cur:
        out.append(" ".join(cur))
    return out


def count(texts: list[str]) -> list[tuple[Counter, int]]:
    """(word counts, length) of each passage, the form `Ranker.rank` wants."""
    return [(Counter(w), len(w)) for w in map(words, texts)]


class Ranker:
    """BM25 over the passages of one page."""

    def __init__(self, pages_with: dict[str, int], pages: int):
        self.pages_with, self.pages = pages_with, pages

    @classmethod
    def load(cls, path: Path = COUNTS) -> "Ranker":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["pages_with"], d["pages"])

    def weight(self, word: str) -> float:
        """Rare words say more: the usual inverse document frequency."""
        d = self.pages_with.get(word, 0)
        return math.log(1 + (self.pages - d + 0.5) / (d + 0.5))

    def rank(self, counts: list[tuple[Counter, int]], query: dict[str, float]) -> list[int]:
        """Passage numbers, best first. `query` maps each word to how much it counts."""
        mean = sum(n for _, n in counts) / max(1, len(counts))
        value = {w: share * self.weight(w) for w, share in query.items()}
        scored = []
        for i, (tf, n) in enumerate(counts):
            norm = 1.2 * (0.25 + 0.75 * n / max(1.0, mean))
            scored.append((-sum(v * tf[w] * 2.2 / (tf[w] + norm) for w, v in value.items() if w in tf), i))
        return [i for _, i in sorted(scored)]


def query_words(query: str, question: str, share: float = 0.5) -> dict[str, float]:
    """The search's words count fully, the question's other words by `share`."""
    out = {w: share for w in content_words(question)}
    out.update({w: 1.0 for w in content_words(query)})
    return out
