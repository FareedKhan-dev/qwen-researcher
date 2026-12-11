"""scripts/snippet_cases.py: cache logged BrowseComp-Plus searches whose result documents we can identify.

Reads OpenResearcher-30B's published BC+ eval logs, draws a seeded sample of the searches that returned a
results page, and resolves each result to a corpus document by its (title, domain). A page is kept only
when every result resolves to exactly one document. The cases and the documents they use are written to
git-ignored runs/data/, because the queries quote BC+ questions (the canary rule): nothing here prints a
query or a snippet, only counts.

    .venv/Scripts/python.exe -X utf8 scripts/snippet_cases.py [n_searches]
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrkit import bcplus, config  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402
from qrkit.browser.validate import logged_searches, page_items, title_index  # noqa: E402

OUT_CASES = config.RUNS / "data" / "snippet_cases.jsonl"
OUT_DOCS = config.RUNS / "data" / "snippet_docs.parquet"


def main(n: int = 3000) -> None:
    t0 = time.time()
    searches = logged_searches()
    rng = random.Random(config.SEED)
    sample = rng.sample(searches, min(n, len(searches)))
    print(f"logged searches with a results page: {len(searches)}, sampled {len(sample)}")
    corpus = Corpus(sorted((bcplus.CORPUS / "data").glob("*.parquet")))
    index = title_index(corpus)
    print(f"corpus {len(corpus)} documents, title index built, {time.time() - t0:.0f} s")
    kept, need, skipped = [], set(), 0
    for query, logged in sample:
        items = page_items(logged)
        ids = []
        for it in items:
            hit = index.get((it["title"], it["domain"]), [])
            if len(hit) != 1:
                break
            ids.append(hit[0])
        if not items or len(ids) != len(items):
            skipped += 1
            continue
        kept.append({"query": query, "docids": ids, "logged": logged})
        need.update(ids)
    OUT_CASES.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CASES.open("w", encoding="utf-8", newline="\n") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    rows = sorted(need, key=int)
    table = pa.table({"docid": rows, "url": [corpus.url_of[d] for d in rows],
                      "text": [corpus.text(d) for d in rows]})
    pq.write_table(table, OUT_DOCS, compression="zstd")
    print(f"pages kept {len(kept)}, skipped {skipped} (a result we could not resolve to one document)")
    print(f"documents {len(rows)}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
