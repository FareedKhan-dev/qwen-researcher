"""scripts/judge_runs.py: grade eval runs with both judges, in one shuffled batch, blind to the system.

  judge_runs.py NAME SYSTEM=RESULTS_DIR [SYSTEM=RESULTS_DIR ...] [--reference]

Each RESULTS_DIR holds an eval run's results.jsonl (pulled from the VM). Every system's final message on
every question goes into one list with the reference system's outputs (with --reference: OpenResearcher-30B's
published final message for the same ids), the list is shuffled with a fixed seed, and both judges grade
it: Qwen3.8-27B first (stage "judge"), then Claude Haiku 5.5 in one batch. A judge sees the question, the
final message and the gold answer, never which system wrote it (notes/hypotheses.md section 7). Identical
requests come from the cache at no cost, so the reference outputs the calibration already graded cost
nothing. A question a run left without a final message is wrong by the sealed rule and is not sent. Writes runs/judge/NAME.json: one row per (system, query id) with both labels, ids only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import clients, config, judge  # noqa: E402

ITEMS = config.RUNS / "bcplus" / "eval_items.jsonl"
OR_LOG = config.RAW / "or_evallogs" / "browsecomp_plus" / "OpenResearcher_30B_A3B" / "evaluated.jsonl"
SHUFFLE_SEED = 20261212


def load_rows(path: Path) -> list[dict]:
    f = path / "results.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("runs", nargs="+", help="SYSTEM=RESULTS_DIR")
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    items = {x["query_id"]: x for x in (json.loads(l) for l in ITEMS.read_text(encoding="utf-8").splitlines() if l.strip())}
    systems: dict[str, dict[str, str]] = {}
    launched: set[str] = set()  # D38: the reference is graded on every question a run launched, finished or not
    for spec in a.runs:
        name, path = spec.split("=", 1)
        systems[name] = {r["query_id"]: r.get("answer") or "" for r in load_rows(Path(path))}
        sent = Path(path) / "launched.jsonl"
        if sent.exists():
            launched |= {json.loads(x)["query_id"] for x in sent.read_text(encoding="utf-8").splitlines() if x.strip()}
    ids = sorted(set().union(*[set(v) for v in systems.values()], launched), key=lambda q: int(q))
    if a.reference:
        ref = {str(r["qid"]): r.get("gen_output") or ""
               for r in (json.loads(x) for x in OR_LOG.read_text(encoding="utf-8").splitlines() if x.strip())}
        systems["reference"] = {q: ref[q] for q in ids if q in ref}
    work = [(f"{s}|{q}", items[q]["question"], ans, items[q]["answer"]) for s, outs in systems.items()
            for q, ans in outs.items() if ans.strip()]
    random.Random(SHUFFLE_SEED).shuffle(work)
    store = clients.Store()
    qw = judge.qwen_verdicts(clients.QwenClient(store), work, role="judge", run=a.name)
    hk = judge.claude_verdicts(clients.ClaudeClient(store), work, role="judge", run=a.name)
    rows = []
    for key in sorted(qw, key=lambda k: (k.split("|")[0], int(k.split("|")[1]))):
        s, q = key.split("|")
        rows.append({"system": s, "query_id": q, "qwen": qw[key]["correct"], "haiku": hk.get(key, {}).get("correct")})
    rows += [{"system": s, "query_id": q, "qwen": False, "haiku": False, "no_answer": True} for s, outs in systems.items()
             for q, ans in outs.items() if not ans.strip()]
    summary = {}
    for s in systems:
        mine = [r for r in rows if r["system"] == s]
        summary[s] = {"n": len(mine), "no_answer": sum(bool(r.get("no_answer")) for r in mine), "qwen_correct": sum(r["qwen"] is True for r in mine),
                      "haiku_correct": sum(r["haiku"] is True for r in mine),
                      "no_verdict": sum(r["qwen"] is None for r in mine),
                      "judges_disagree": sum(r["qwen"] != r["haiku"] for r in mine)}
    summary["spent"] = {"qwen_credits_total": round(store.spent("qwen"), 1),
                        "claude_usd_total": round(store.spent("claude"), 4)}
    out = config.RUNS / "judge" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
