"""scripts/gap_fresh.py: where the 4B model loses to OpenResearcher-30B on the fresh questions (exploratory, after amendment 8).

    python scripts/gap_fresh.py --judge runs/judge/fresh.json --base runs/eval/base_fresh --trained runs/eval/trained_fresh \
        --out runs/eval/fresh_gap.json

It runs on the VM after scripts/analyze_fresh.py and is not part of the sealed analysis: it sorts the questions to show what
to work on next, since his goal is to come close to the 30B model. For each of our two systems against the reference, with
the same labels as the sealed analysis (the primary judge): both right, only ours, only the 30B model, neither. Each question
ours got wrong is then placed at the furthest point our system reached: the answer's page never found, found but not read,
read but not marked as fitting, marked as fitting, or a note that names the gold answer (qrkit.answers.rule_match, a strict
string rule, so this last count is a lower bound). A wrong answer with the gold answer in a note is a loss in choosing, the
others are losses in reaching. Also who answered, the searcher or the writer. Counts and ids only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_fresh  # noqa: E402

from qrkit import answers, config  # noqa: E402

STAGES = ("not finished", "page never found", "page found, not read", "page read, not marked", "page marked as fitting", "a note names the answer")


def furthest(r: dict | None, gold: str) -> str:
    if not analyze_fresh.finished(r):
        return STAGES[0]
    if any(answers.rule_match(n.get("answer"), gold) for n in r.get("notes") or []):
        return STAGES[5]
    for key, name in (("gold_noted", STAGES[4]), ("gold_read", STAGES[3]), ("gold_found", STAGES[2])):
        if r.get(key):
            return name
    return STAGES[1]


def against_reference(judged: list[dict], system: str, rows: dict[str, dict], ids: list[str], gold: dict[str, str]) -> dict:
    ours, _ = analyze_fresh.labels(judged, system, ids)
    ref, _ = analyze_fresh.labels(judged, "reference", ids)
    groups = {"both": [], "ours_only": [], "reference_only": [], "neither": []}
    for q, a, b in zip(ids, ours, ref):
        groups["both" if a and b else "ours_only" if a else "reference_only" if b else "neither"].append(q)
    wrong = [q for q, a in zip(ids, ours) if not a]
    return {"n": len(ids), "ours_right": sum(ours), "reference_right": sum(ref), **{k: len(v) for k, v in groups.items()},
            "reference_only_reached": dict(Counter(furthest(rows.get(q), gold[q]) for q in groups["reference_only"])),
            "all_wrong_reached": dict(Counter(furthest(rows.get(q), gold[q]) for q in wrong)),
            "wrong_by": dict(Counter((rows.get(q) or {}).get("by") or "nobody" for q in wrong)),
            "right_by": dict(Counter((rows.get(q) or {}).get("by") or "nobody" for q, a in zip(ids, ours) if a)),
            "ids": groups}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--trained", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=str(config.RUNS / "bcplus" / "eval_items.jsonl"))
    a = ap.parse_args(argv)
    judged = json.loads(Path(a.judge).read_text(encoding="utf-8"))["rows"]
    gold = {x["query_id"]: x["answer"] for x in analyze_fresh.jsonl(Path(a.items))}
    base = {r["query_id"]: r for r in analyze_fresh.jsonl(Path(a.base) / "results.jsonl")}
    trained = {r["query_id"]: r for r in analyze_fresh.jsonl(Path(a.trained) / "results.jsonl")}
    launched = list(dict.fromkeys(r["query_id"] for r in analyze_fresh.jsonl(Path(a.base) / "launched.jsonl")))
    done = [q for q in launched if analyze_fresh.finished(base.get(q))]
    out = {"base_fresh": against_reference(judged, "base_fresh", base, launched, gold),
           "trained_fresh": against_reference(judged, "trained_fresh", trained, done, gold)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: y for x, y in v.items() if x != "ids"} for k, v in out.items()}, indent=1))
    return out


if __name__ == "__main__":
    main()
