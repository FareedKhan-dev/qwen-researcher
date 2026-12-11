"""vm/depth.py: how far down the list does a question's own text find its pages? (VM, questions free for trial and error)

    python vm/depth.py --ids runs/eval/reading_ids.jsonl

Three searches that need no model: the whole question, each of its sentences, and both mixed. For each the number of
questions with a page that holds the answer among the first 5 to 200 pages. Output: counts, runs/eval/depth.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qrkit import config  # noqa: E402
from qrkit.browser.dense import DenseSearcher  # noqa: E402

DEPTHS = (5, 10, 15, 25, 35, 50, 75, 100, 150, 200)


def sentences(question: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.?!;])\s+|\n+", question) if len(p.split()) >= 5]
    return parts or [question]


def braid(lists: list[list[str]]) -> list[str]:
    """Several result lists as one, taking turns, every page once."""
    out = dict.fromkeys(d for row in itertools.zip_longest(*lists) for d in row if d is not None)
    return list(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--index", default=config.VM_INDEX_GLOB)
    a = ap.parse_args()
    t0 = time.time()
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    qids = [json.loads(x)["query_id"] for x in Path(a.ids).read_text(encoding="utf-8").splitlines() if x.strip()]
    engine = DenseSearcher(os.path.expanduser(a.index))
    table = {}
    n_sent = []
    for q in qids:
        text = items[q]["question"]
        parts = sentences(text)
        n_sent.append(len(parts))
        whole = [str(d) for d, _ in engine.search(text, 200)]
        by_part = [[str(d) for d, _ in engine.search(p, 200)] for p in parts]
        table[q] = {"whole": whole, "sentences": braid(by_part), "mixed": braid([whole, braid(by_part)])}
    report = {"questions": len(qids), "sentences_per_question": sorted(n_sent)}
    for kind in ("gold", "evidence"):
        for way in ("whole", "sentences", "mixed"):
            want = {q: set(items[q]["gold"]) | (set(items[q]["evidence"]) if kind == "evidence" else set()) for q in qids}
            report[f"{kind} {way}"] = {d: sum(bool(set(table[q][way][:d]) & want[q]) for q in qids) for d in DEPTHS}
            print(f"  {kind:8s} {way:10s} " + "  ".join(f"{d}:{n}" for d, n in report[f'{kind} {way}'].items()), flush=True)
    share = [len(set(table[q]["whole"][:50]) & set(items[q]["evidence"])) / max(1, len(set(items[q]["evidence"]))) for q in qids]
    report["evidence_share_in_first_50"] = round(sum(share) / len(share), 3)
    Path("runs/eval/depth.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"  mean share of a question's evidence pages in its first 50: {report['evidence_share_in_first_50']:.0%}; sentences a question {sorted(n_sent)[len(n_sent) // 2]}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
