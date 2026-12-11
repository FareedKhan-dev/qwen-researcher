"""scripts/reader_cases.py: pages with known labels, to test the reader before it is used (dev questions only).

    .venv/Scripts/python.exe scripts/reader_cases.py     ->  runs/bcplus/reader_cases.jsonl (git-ignored)

Each case is a page and the search that found it, taken from OpenResearcher-30B's published log on our 60 dev questions.
The benchmark says which pages hold the answer (gold) and which support a step (evidence). Everything else among the
first five results of those searches is a page the reader should turn down. No test question is touched.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpt_oss.tools.simple_browser.page_contents import get_domain  # noqa: E402

from qrkit import config  # noqa: E402
from qrkit.browser.backend import Corpus, parse_page  # noqa: E402
from qrkit.browser.validate import LOGS, page_items  # noqa: E402

OUT = config.RUNS / "bcplus" / "reader_cases.jsonl"
PER_QUESTION = {"gold": 2, "evidence": 2, "other": 4}
SEED = 20261211


def query_of(call: dict) -> str:
    args = (call.get("function") or {}).get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return ""
    return str(args.get("query", ""))


def main() -> None:
    t0 = time.time()
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    dev = {q for q, x in items.items() if x["split"] == "dev"}
    corpus = Corpus(sorted((config.RAW / "bcplus_corpus").rglob("*.parquet")))
    by_mark = defaultdict(list)  # a results page shows a title and a site, which name the page in nearly all cases
    ids, urls, texts = (corpus.table.column(c) for c in ("docid", "url", "text"))
    for i in range(len(corpus)):
        raw = texts[i].as_py() or ""
        by_mark[(parse_page(str(ids[i].as_py()), raw[:3000])[0], get_domain(urls[i].as_py() or ""))].append(str(ids[i].as_py()))
    print(f"  {len(corpus):,} pages, {len(by_mark):,} different title and site pairs, {time.time() - t0:.0f} s", flush=True)
    rng, out = random.Random(SEED), []
    for shard in sorted(LOGS.glob("node_0_shard_*.jsonl")):
        for line in shard.open(encoding="utf-8"):
            d = json.loads(line) if line.strip() else {}
            qid = str(d.get("qid"))
            if qid not in dev:
                continue
            gold, evidence = set(items[qid]["gold"]), set(items[qid]["evidence"])
            found: dict[str, tuple[str, str, int]] = {}
            for m, nxt in zip(d["messages"], d["messages"][1:]):
                calls = m.get("tool_calls") or []
                if m["role"] != "assistant" or not calls or nxt["role"] != "tool" or "Search Results" not in (nxt.get("content") or ""):
                    continue
                query = query_of(calls[0])
                for rank, it in enumerate(page_items(nxt["content"])):
                    docs = by_mark.get((it["title"], it["domain"]), [])
                    if len(docs) != 1 or docs[0] in found or not query:
                        continue
                    label = "gold" if docs[0] in gold else "evidence" if docs[0] in evidence else "other"
                    if label != "other" or rank < 5:
                        found[docs[0]] = (label, query, rank)
            for label, most in PER_QUESTION.items():
                pool = sorted(k for k, v in found.items() if v[0] == label)
                for docid in rng.sample(pool, min(most, len(pool))):
                    out.append({"query_id": qid, "docid": docid, "label": label, "query": found[docid][1], "rank": found[docid][2]})
    OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8", newline="\n")
    print(f"  {len(out)} cases on {len({x['query_id'] for x in out})} dev questions: {dict(Counter(x['label'] for x in out))}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
