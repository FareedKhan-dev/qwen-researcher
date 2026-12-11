"""scripts/word_counts.py: in how many pages of the benchmark's library each word occurs, over every tenth page.

    .venv/Scripts/python.exe scripts/word_counts.py     ->  runs/data/word_counts.json.gz

The weights of `qrkit/browser/passages.py`. Words found in a single page are left out: they get the weight of a word
that was never seen, which is nearly the same.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import config  # noqa: E402
from qrkit.browser import passages  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402

EVERY = 10


def main() -> None:
    t0 = time.time()
    corpus = Corpus(sorted((config.RAW / "bcplus_corpus").rglob("*.parquet")))
    column, found, n = corpus.table.column("text"), Counter(), 0
    for i in range(0, len(corpus), EVERY):
        found.update(set(passages.words(column[i].as_py())))
        n += 1
    kept = {w: c for w, c in found.items() if c >= 2}
    passages.COUNTS.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(passages.COUNTS, "wt", encoding="utf-8") as f:
        json.dump({"pages": n, "pages_with": kept}, f, ensure_ascii=False)
    print(f"  {n:,} pages, {len(found):,} different words, {len(kept):,} kept, {passages.COUNTS.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
