"""scripts/teacher_demo.py: Qwen3.8-Flash-Next writes research trajectories offline, on a laptop (Part I).

  teacher_demo.py --out run2 [--limit N] [--workers 5]   the 20 questions set aside in section 23, one try each
  teacher_demo.py --out run2 --grade                     grade them, and GPT-OSS-120B's two tries on the same questions

The library is the small one of scripts/mini_index.py, searched with BM25. At most 50 turns a question, stage
"teacher" (sub-cap 200 credits). Every API answer is cached, so a rerun replays for free. Writes
qwen.jsonl and graded.json under runs/teacher/OUT. The first run (no OUT) could not open a page by its number (D28), so
the notebook uses run2. The questions come from the released training data.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.parquet as pq  # noqa: E402

from qrkit import answers, clients, config, judge, released, teacher  # noqa: E402
from qrkit.browser.backend import Bm25Searcher, Corpus, CorpusBackend  # noqa: E402
from qrkit.browser.render import Browser  # noqa: E402

OUT = config.RUNS / "teacher"
INDEX = config.ROOT / ".cache" / "mini_bm25"


class Shared:
    """One searcher for every episode, one search at a time."""

    def __init__(self, inner):
        self.inner, self.lock = inner, threading.Lock()

    def search(self, query: str, topn: int):
        with self.lock:
            return self.inner.search(query, topn)


def questions() -> list[dict]:
    """The demo questions with their gold answers, in the sealed order."""
    want = json.loads((config.RUNS / "data" / "selection.json").read_text(encoding="utf-8"))["demo_questions"]
    got = {}
    for p in released.seed_files(42):
        for r in pq.read_table(p, columns=["qid", "question", "answer"], filters=[("qid", "in", want)]).to_pylist():
            got[int(r["qid"])] = {"qid": int(r["qid"]), "question": r["question"], "gold": r["answer"]}
    return [got[q] for q in want]


def run(limit: int, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "qwen.jsonl"
    done = {json.loads(x)["qid"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()} if path.exists() else set()
    todo = [q for q in questions()[: limit or None] if q["qid"] not in done]
    t0 = time.time()
    corpus = Corpus(sorted((config.RAW / "or_corpus" / "data").glob("*.parquet")))
    searcher = Shared(Bm25Searcher(corpus, INDEX))
    print(f"  {len(corpus):,} pages ready in {time.time() - t0:.0f} s; {len(todo)} questions to go", flush=True)
    store = clients.Store()
    client, lock = clients.QwenClient(store), threading.Lock()

    def one(q: dict) -> None:
        res = teacher.run_chat_episode(client, config.QFLASH, q["question"], Browser(CorpusBackend(corpus, searcher)),
                                       run="teacher_demo")
        rule = answers.rule_match(released.exact_answer(res["answer"]) or "", q["gold"])
        with lock, path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(q | {"rule": bool(rule)} | res, ensure_ascii=False) + "\n")
        print(f"  question {q['qid']:>5}: {res['end']:<10} {res['requests']:>3} requests, {res['calls']}, "
              f"{res['seconds']:.0f} s, rule says {'correct' if rule else 'not shown correct'}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    print(f"  credits spent on this stage so far: {store.spent('qwen', 'teacher'):.1f}", flush=True)


def grade() -> None:
    """Both judges on every final message: the Qwen teacher's, and GPT-OSS-120B's two on the same questions."""
    qs = {q["qid"]: q for q in questions()}
    items, rows = [], []
    for r in (json.loads(x) for x in (OUT / "qwen.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()):
        items.append((f"qwen|{r['qid']}", r["question"], r["answer"], r["gold"]))
    for seed in (42, 43):
        for q in qs.values():
            msgs = released.read_row(q["qid"], seed)["messages"]
            finals = [released.text_of(m) for m in msgs if m["role"] == "assistant" and m["channel"] == "final"]
            items.append((f"gptoss{seed}|{q['qid']}", q["question"], finals[-1] if finals else "", q["gold"]))
    store = clients.Store()
    a = judge.qwen_verdicts(clients.QwenClient(store), items, role="teacher", run="teacher_grade")
    b = judge.claude_verdicts(clients.ClaudeClient(store), items, role="teacher", run="teacher_grade")
    for iid, *_ in items:
        who, qid = iid.split("|")
        rows.append({"who": who, "qid": int(qid), "qwen": a[iid]["correct"], "haiku": b[iid]["correct"]})
    (OUT / "graded.json").write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    for who in ("qwen", "gptoss42", "gptoss43"):
        mine = [r for r in rows if r["who"] == who]
        print(f"  {who:<10} {sum(bool(r['qwen']) for r in mine)} of {len(mine)} correct, the second judge says {sum(bool(r['haiku']) for r in mine)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    global OUT
    OUT = OUT / a.out
    grade() if a.grade else run(a.limit, a.workers)


if __name__ == "__main__":
    main()
