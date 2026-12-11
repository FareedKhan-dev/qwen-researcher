"""scripts/exposure.py: would the answer have been on the screen, had a search shown its results another way?

    .venv/Scripts/python.exe scripts/exposure.py

In the test a search shows a title and a preview of 180 characters for each result. On 24 of 34 questions the page
with the answer was among them, and the untrained model opened it on 6 (D31). This script replays the searches the
two models really made, with the pages the search engine really returned, and lays each results page out in other
ways: the beginning of the first pages, or the passages of each page that fit the query best. For every layout it
counts the questions on which a page that holds the answer shows it, how many searches that takes, and what a
results page costs in tokens. Nothing is generated and no model is called. Output: runs/data/exposure.json, with
counts and ids only.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrkit import answers, config  # noqa: E402
from qrkit.browser.backend import Corpus, parse_page, snippet  # noqa: E402

RUNS = config.RUNS / "vm" / "phase_c" / "runs_eval"
OUT = config.RUNS / "data" / "exposure.json"
WORD = re.compile(r"\w+", re.UNICODE)
STOP = set("a an and are as at be but by for from had has have he her his in is it its of on or she that the their they this to was were "
           "which who whose with what when where how did does do not no than then there these those into over under after before".split())


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def windows(body: str, size: int) -> list[str]:
    """The page cut into passages of about `size` words, at line and sentence ends where it can be."""
    parts = [p for p in re.split(r"(?<=[.!?])\s+|\n+", body) if p.strip()]
    out, cur, n = [], [], 0
    for p in parts:
        k = len(p.split())
        if k > size:  # a sentence longer than a passage (tables, lists without stops) is cut by words
            if cur:
                out.append(" ".join(cur))
                cur, n = [], 0
            ws = p.split()
            out.extend(" ".join(ws[i:i + size]) for i in range(0, len(ws), size))
            continue
        if n + k > size and cur:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += k
    if cur:
        out.append(" ".join(cur))
    return out


def idf_table(corpus: Corpus, every: int = 10) -> tuple[Counter, int]:
    """In how many pages each word occurs, over every tenth page of the library."""
    df, n = Counter(), 0
    col = corpus.table.column("text")
    for i in range(0, len(corpus), every):
        df.update(set(words(col[i].as_py())))
        n += 1
    return df, n


class Scorer:
    """BM25 over the passages of one page, with word weights from the whole library."""

    def __init__(self, df: Counter, n: int):
        self.df, self.n = df, n

    def idf(self, w: str) -> float:
        d = self.df.get(w, 0)
        return math.log(1 + (self.n - d + 0.5) / (d + 0.5))

    def rank(self, counts: tuple, query: dict[str, float]) -> list[int]:
        """Passage numbers, best first. `counts` holds one (word counts, length) pair per passage."""
        avg = sum(n for _, n in counts) / max(1, len(counts))
        value = {w: weight * self.idf(w) for w, weight in query.items()}
        scored = []
        for i, (tf, n) in enumerate(counts):
            norm = 1.2 * (0.25 + 0.75 * n / max(1, avg))
            scored.append((-sum(v * tf[w] * 2.2 / (tf[w] + norm) for w, v in value.items() if w in tf), i))
        return [i for _, i in sorted(scored)]


def main() -> None:
    t0 = time.time()
    corpus = Corpus(sorted((config.RAW / "bcplus_corpus").rglob("*.parquet")))
    df, n = idf_table(corpus)
    scorer = Scorer(df, n)
    print(f"  {len(corpus)} pages, word counts over {n} of them, {time.time() - t0:.0f} s", flush=True)
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}

    @lru_cache(maxsize=4096)
    def body(docid: str) -> str:
        return parse_page(docid, corpus.text(docid) or "")[1]

    @lru_cache(maxsize=None)
    def cut(docid: str, size: int) -> tuple:
        ps = windows(body(docid), size)
        ws = [words(p) for p in ps]
        return tuple(ps), tuple((Counter(w), len(w)) for w in ws)

    @lru_cache(maxsize=None)
    def order_of(docid: str, size: int, query: str, qid: str, share: float) -> tuple:
        return tuple(scorer.rank(cut(docid, size)[1], query_weights(query, items[qid]["question"], share)))

    def query_weights(query: str, question: str, share: float) -> dict[str, float]:
        q = {w: 1.0 for w in words(query) if w not in STOP}
        for w in words(question):
            if share and w not in STOP and w not in q:
                q[w] = share
        return q

    # name, results shown, words per passage, passages per page, how much the question's own words count, never the same passage twice
    layouts = [
        ("preview of 180 characters, 14 results", 14, 0, 0, 0.0, False),
        ("start of the page, 5 x 380 words", 5, 380, -1, 0.0, False),
        ("best passage, 5 x 150 words", 5, 150, 1, 0.0, False),
        ("best passage, 10 x 100 words", 10, 100, 1, 0.0, False),
        ("best passage, 10 x 150 words", 10, 150, 1, 0.0, False),
        ("best passage, 5 x 300 words", 5, 300, 1, 0.0, False),
        ("best two, 5 x 2 x 150 words", 5, 150, 2, 0.0, False),
        ("best passage with the question, 5 x 150", 5, 150, 1, 0.5, False),
        ("best passage with the question, 10 x 100", 10, 100, 1, 0.5, False),
        ("best two with the question, 5 x 2 x 150", 5, 150, 2, 0.5, False),
        ("best new passage, 5 x 150", 5, 150, 1, 0.0, True),
        ("best new passage with the question, 5 x 150", 5, 150, 1, 0.5, True),
        ("best new passage with the question, 10 x 100", 10, 100, 1, 0.5, True),
        ("best two new with the question, 5 x 2 x 150", 5, 150, 2, 0.5, True),
    ]
    report = {"layouts": {}, "answer_on_gold_page": {}}
    holds = {}
    for run in ("base_test", "trained_test"):
        rows = [json.loads(x) for x in (RUNS / run / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            it = items[r["query_id"]]
            a = f" {answers.normalize_answer(it['answer'])} "
            holds[r["query_id"]] = {d for d in it["gold"] if a in f" {answers.normalize_answer(body(d))} "}
        report["answer_on_gold_page"][run] = sum(bool(holds[r["query_id"]]) for r in rows)
        print(f"  {run}: a gold page holds the answer word for word on {report['answer_on_gold_page'][run]} of {len(rows)} questions", flush=True)
        for name, top, size, per_page, share, fresh in layouts:
            first, cost, searches = {}, 0, 0
            for r in rows:
                it, shown, last = items[r["query_id"]], set(), None
                a = f" {answers.normalize_answer(it['answer'])} "
                k = 0
                for turn, e in zip([t for t in r["turns"] if t.get("kind") == "call"], r["calls_log"]):
                    if e["name"] != "browser.search" or not e.get("hits"):
                        continue
                    k += 1
                    q = str(turn["args"].get("query", ""))
                    if k > 1 and q == last:  # the same words again: the page would be the same
                        if not fresh:
                            continue
                    last = q
                    for d in e["hits"][:top]:
                        if per_page == 0:
                            texts = [snippet(q, body(d))]
                        elif per_page < 0:
                            texts = [" ".join(body(d).split()[:size])]
                        else:
                            ps = cut(d, size)[0]
                            pick = [i for i in order_of(d, size, q, r["query_id"], share) if not fresh or (d, i) not in shown][:per_page]
                            shown.update((d, i) for i in pick)
                            texts = [ps[i] for i in pick]
                        cost += sum(len(t) for t in texts) // 4
                        if d in holds[r["query_id"]] and any(a in f" {answers.normalize_answer(t)} " for t in texts):
                            first.setdefault(r["query_id"], k)
                    searches += 1
            by = {c: sum(v <= c for v in first.values()) for c in (1, 3, 5, 10, 20, 1000)}
            report["layouts"].setdefault(name, {})[run] = {"questions": len(first), "within": by, "tokens_per_search": round(cost / max(1, searches)),
                                                          "query_ids": sorted(first, key=int)}
            print(f"    {name:46s} answer visible on {len(first):2d}   within 1/3/5/10/20 searches {by[1]:2d} {by[3]:2d} {by[5]:2d} {by[10]:2d} {by[20]:2d}"
                  f"   about {cost / max(1, searches):5.0f} tokens a search", flush=True)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"  wrote {OUT.relative_to(ROOT)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
