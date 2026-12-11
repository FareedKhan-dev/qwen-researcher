"""scripts/mini_index.py: the keyword index of the small offline library the Qwen teacher searches (Part I).

The library is the first two of the 98 shards of OpenResearcher's corpus: 303,636 pages, of which about the first
10,000 are the pages gathered for the questions and the rest are web pages drawn at random. BM25 over the first
20,000 characters of each page (a few pages are whole books), so the index builds on a laptop in minutes. The
browser still opens full pages. Writes .cache/mini_bm25/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from qrkit import config  # noqa: E402

OUT = config.ROOT / ".cache" / "mini_bm25"
INDEX_CHARS = 20_000


def main() -> None:
    import bm25s
    t0 = time.time()
    texts: list[str] = []
    for p in sorted((config.RAW / "or_corpus" / "data").glob("*.parquet")):
        texts += pc.utf8_slice_codeunits(pq.read_table(p, columns=["text"]).column("text"), 0, INDEX_CHARS).to_pylist()
    print(f"  {len(texts):,} pages, {sum(map(len, texts)) / 1e6:,.0f} M characters, {time.time() - t0:.0f} s", flush=True)
    tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
    del texts
    print(f"  {len(tokens.vocab):,} different words, {time.time() - t0:.0f} s", flush=True)
    index = bm25s.BM25()
    index.index(tokens, show_progress=False)
    OUT.mkdir(parents=True, exist_ok=True)
    index.save(str(OUT))
    print(f"  saved to {OUT.name}: {sum(f.stat().st_size for f in OUT.iterdir()) / 1e6:,.0f} MB, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
