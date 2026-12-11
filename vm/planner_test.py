"""vm/planner_test.py: which first five searches reach the most pages with an answer? (VM, before the planner is used)

    python vm/planner_test.py --model base --ids runs/eval/reading_ids.jsonl

Three ways to spend the first 25 pages of a question, on questions that are free for trial and error:
  whole    the question itself as one search, 25 pages down its list
  planned  five searches from the planner, the five best unread pages of each
  both     the question itself and four searches from the planner, five pages each
The rule, written before the first run: the way that reaches a page with the answer on the most questions is used, and on a
tie the one with the question in it. For comparison, the untrained model's own first five searches reach one on 15 of the
34 questions of the sealed test, the trained model's on 12. Output: counts, choice_<model>.json. The searches themselves
quote the questions and stay in runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reading  # noqa: E402

from qrkit import config, reading, template  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402

WAYS, PAGES, EACH = ("whole", "planned", "both"), 25, 5


def read_by(searches: list[str], each: int, hits: dict[str, list[str]]) -> list[str]:
    """The pages a reader would get: the best unread ones of every search."""
    read: list[str] = []
    for q in searches:
        read += [d for d in hits[q] if d not in read][:each]
    return read


def choose(reach: dict[str, dict]) -> dict:
    """The rule above."""
    best = max(("both", "planned", "whole"), key=lambda w: reach[w]["gold"])  # max keeps the first of a tie
    return {"both": {"sweep": 5, "ask_whole": True}, "planned": {"sweep": 5, "ask_whole": False}, "whole": {"sweep": 1, "ask_whole": True}}[best]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default="runs/eval/planner_test")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--corpus", default=config.VM_CORPUS_GLOB)
    ap.add_argument("--index", default=config.VM_INDEX_GLOB)
    a = ap.parse_args()
    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    items = {x["query_id"]: x for x in map(json.loads, eval_reading.ITEMS.read_text(encoding="utf-8").splitlines())}
    qids = [json.loads(x)["query_id"] for x in Path(a.ids).read_text(encoding="utf-8").splitlines() if x.strip()]
    template.tokenizer()  # loaded once, before the threads ask for it
    server = eval_reading.Server(f"http://127.0.0.1:{a.port}", a.model, dict(reading.GENERAL))
    with cf.ThreadPoolExecutor(max_workers=32) as pool:
        plans = dict(zip(qids, pool.map(lambda q: reading.plan_searches(items[q]["question"], EACH, server, f"plan_test:{q}"), qids)))
    planned_s = time.time() - t0

    from qrkit.browser.dense import DenseSearcher  # needs torch and the GPU

    corpus = Corpus([Path(p) for p in sorted(glob.glob(os.path.expanduser(a.corpus)))])
    engine, reach, rows = DenseSearcher(os.path.expanduser(a.index)), {w: {"gold": 0, "evidence": 0, "pages": 0} for w in WAYS}, []
    for q in qids:
        it = items[q]
        hits = {s: [str(d) for d, _ in engine.search(s, 50) if corpus.text(str(d))] for s in dict.fromkeys([it["question"], *plans[q]])}
        got = {"whole": read_by([it["question"]], PAGES, hits), "planned": read_by(plans[q], EACH, hits), "both": read_by([it["question"], *plans[q][:EACH - 1]], EACH, hits)}
        for w, read in got.items():
            reach[w]["gold"] += bool(set(read) & set(it["gold"]))
            reach[w]["evidence"] += bool(set(read) & (set(it["gold"]) | set(it["evidence"])))
            reach[w]["pages"] += len(read)
        rows.append({"query_id": q, "searches": plans[q], **{w: bool(set(r) & set(it["gold"])) for w, r in got.items()}})
    with (out / f"plans_{a.model}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    choice = choose(reach) | {"model": a.model, "questions": len(qids), "reach": reach, "searches_planned": sum(map(len, plans.values())),
                              "used_34": {w: sum(r[w] for r in rows[:34]) for w in WAYS}, "planning_seconds": round(planned_s, 1)}
    (out / f"choice_{a.model}.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(f"  {json.dumps(choice)}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
