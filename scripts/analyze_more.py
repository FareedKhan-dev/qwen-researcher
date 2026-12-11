"""scripts/analyze_more.py: the verdict of amendment 9 (H10) and its other rows, from the judges' labels.

    python scripts/analyze_more.py --judge runs/judge/more.json --run runs/eval/base_more \
        --fresh-judge runs/judge/fresh.json --fresh-run runs/eval/base_fresh --out runs/eval/more_analysis.json

It runs on the VM, after the laptop has graded the run with scripts/judge_runs.py (his rule: no analysis on the laptop).
Labels are the primary judge's, an item it gave no verdict on takes the second judge's label and is counted, and a launched
question without a finished row counts as wrong, all as in scripts/analyze_fresh.py, whose functions it uses. Counts and ids
only. The gold answers are read for the exploratory stages of scripts/gap_fresh.py and never written out.

- H10, on the new questions (base_more, the test split's sealed order from its 93rd question on): the untrained 4B model in the
  second harness reaches at least 0.8 of OpenResearcher-30B's accuracy on the same questions. The ratio of their right
  answers, with 10,000 resamples of the questions (seed 0), is met if its one-sided 95% lower bound (the 5th percentile) is
  at least 0.8. Reported with the two-sided 95% interval, both shares with Wilson intervals, the paired difference with its
  95% bootstrap interval and an exact McNemar test of the two systems.
- Sensitivity: H10 with the second judge.
- Exploratory: all fresh questions together (amendment 8's 58 and the new ones, a decision taken after the 58 were seen),
  who answered, how far each wrong answer came, the cost per question, and whether the run's settings equal amendment 8's.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_fresh  # noqa: E402
import gap_fresh  # noqa: E402

from qrkit import config, stats  # noqa: E402

THRESHOLD = 0.8  # the sealed H5's share of OpenResearcher-30B's accuracy


def ratio_bounds(a: list[int], b: list[int], n: int = 10000, seed: int = config.SEED) -> dict:
    """sum(a) / sum(b) over the same questions, with the two-sided 95% interval and the one-sided 95% lower bound. The
    questions are resampled as in analyze_fresh.ratio_bootstrap, so the same seed gives the same draws."""
    if not a or not sum(b):
        return {"ratio": None, "low": None, "high": None, "low_one_sided": None}
    rng, m, vals = random.Random(seed), len(a), []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        sb = sum(b[i] for i in idx)
        vals.append(sum(a[i] for i in idx) / sb if sb else float("inf"))
    vals.sort()
    return {"ratio": round(sum(a) / sum(b), 4), "low": round(vals[int(0.025 * n)], 4), "high": round(vals[int(0.975 * n) - 1], 4),
            "low_one_sided": round(vals[int(0.05 * n)], 4)}


def h10(ours: list[int], ref: list[int]) -> dict:
    r = ratio_bounds(ours, ref)
    mc = stats.mcnemar_exact(ours, ref)
    boot = stats.paired_bootstrap(ours, ref) if ours else {"diff": 0.0, "low": 0.0, "high": 0.0}
    k, kr, n = sum(ours), sum(ref), len(ours)
    return {"n": n, "ours_right": k, "reference_right": kr,
            "ours_share": round(k / max(1, n), 4), "ours_ci95": [round(x, 4) for x in stats.wilson(k, n)],
            "reference_share": round(kr / max(1, n), 4), "reference_ci95": [round(x, 4) for x in stats.wilson(kr, n)],
            "ratio": r["ratio"], "ratio_ci95": [r["low"], r["high"]], "ratio_low_one_sided": r["low_one_sided"],
            "ours_only": mc["a_only"], "reference_only": mc["b_only"], "p_two_sided": mc["p_two_sided"],
            "diff": round(boot["diff"], 4), "diff_ci95": [round(boot["low"], 4), round(boot["high"], 4)],
            "met": r["low_one_sided"] is not None and r["low_one_sided"] >= THRESHOLD}


def cost(rows: dict[str, dict], ids: list[str]) -> dict:
    """Medians over the finished questions: pages read, seconds and the searcher's calls."""
    mine = [rows[q] for q in ids if analyze_fresh.finished(rows.get(q))]
    if not mine:
        return {"pages_read": None, "seconds": None, "searcher_calls": None}
    return {"pages_read": statistics.median(r.get("pages_read") or 0 for r in mine), "seconds": round(statistics.median(r.get("seconds") or 0 for r in mine), 1),
            "searcher_calls": statistics.median(sum((r.get("calls") or {}).values()) for r in mine)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fresh-judge", required=True)
    ap.add_argument("--fresh-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=str(config.RUNS / "bcplus" / "eval_items.jsonl"))
    a = ap.parse_args(argv)
    judged = json.loads(Path(a.judge).read_text(encoding="utf-8"))["rows"]
    fresh = json.loads(Path(a.fresh_judge).read_text(encoding="utf-8"))["rows"]
    rows = {r["query_id"]: r for r in analyze_fresh.jsonl(Path(a.run) / "results.jsonl")}
    launched = list(dict.fromkeys(r["query_id"] for r in analyze_fresh.jsonl(Path(a.run) / "launched.jsonl")))
    fresh_ids = list(dict.fromkeys(r["query_id"] for r in analyze_fresh.jsonl(Path(a.fresh_run) / "launched.jsonl")))
    out: dict = {"N": len(launched), "finished": sum(analyze_fresh.finished(rows.get(q)) for q in launched),
                 "overlap_with_amendment8": sorted(set(launched) & set(fresh_ids), key=int)}
    for judge, key in (("qwen", "primary"), ("haiku", "second")):
        ours, fb_ours = analyze_fresh.labels(judged, "base_more", launched, judge)
        ref, fb_ref = analyze_fresh.labels(judged, "reference", launched, judge)
        out[key] = {"H10": h10(ours, ref), "fallback_labels": {"base_more": fb_ours, "reference": fb_ref}}
    out["H10"] = out["primary"]["H10"]
    out["sensitivity"] = {"H10_second_judge": out["second"]["H10"]}
    ours, _ = analyze_fresh.labels(judged, "base_more", launched)
    ref, _ = analyze_fresh.labels(judged, "reference", launched)
    ours8, _ = analyze_fresh.labels(fresh, "base_fresh", fresh_ids)
    ref8, _ = analyze_fresh.labels(fresh, "reference", fresh_ids)
    gold = {x["query_id"]: x["answer"] for x in analyze_fresh.jsonl(Path(a.items))}
    same = (Path(a.run) / "settings.json").read_text(encoding="utf-8") == (Path(a.fresh_run) / "settings.json").read_text(encoding="utf-8")
    pairs = [(r["qwen"], r["haiku"]) for r in judged if r["qwen"] is not None and r["haiku"] is not None]
    out["exploratory"] = {"all_fresh": h10(ours8 + ours, ref8 + ref), "settings_identical_to_amendment8": same,
                          "judges_agree": round(sum(x == y for x, y in pairs) / max(1, len(pairs)), 4),
                          "behaviour": analyze_fresh.behaviour(rows, launched), "cost_medians": cost(rows, launched),
                          "gap": gap_fresh.against_reference(judged, "base_more", rows, launched, gold)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "exploratory"}, indent=1))
    return out


if __name__ == "__main__":
    main()
