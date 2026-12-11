"""scripts/analyze_fresh.py: the verdicts of amendment 8 (H8 and H9) and its other rows, from the judges' labels.

    python scripts/analyze_fresh.py --judge runs/judge/fresh.json --sealed runs/judge/test.json \
        --base runs/eval/base_fresh --trained runs/eval/trained_fresh --out runs/eval/fresh_analysis.json

It runs on the VM, after the laptop has graded both runs with scripts/judge_runs.py (his rule: no analysis on the laptop).
Labels are the primary judge's. An item it gave no verdict on takes the second judge's label, and such items are counted,
as in scripts/analyze.py. A question without a finished row counts as wrong. Counts and ids only: no benchmark text is read.

- H8: base_fresh's right answers over the N questions it launched, against the old harness on the sealed test (system
  "base" of runs/judge/test.json, 7 of 34 by the primary judge). One-sided Fisher exact test at 0.05.
- H9: on the questions base_fresh finished, trained_fresh against base_fresh, paired. One-sided exact McNemar at 0.05, with
  the paired difference and its 95% bootstrap interval.
- Sensitivity: H9 on the questions both runs finished, and H8 and H9 with the second judge.
- Exploratory: OpenResearcher-30B (system "reference") on the same questions by our primary judge, and the new harness's
  accuracy over it with a 95% bootstrap interval (how close the 4B model comes), who answered, and how often a page with
  the answer was found, read and noted.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import config, stats  # noqa: E402

OLD = "base"  # the sealed test's untrained model in the old harness


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def finished(r: dict | None) -> bool:
    return r is not None and not str(r.get("end", "")).startswith("crash")


def labels(judged: list[dict], system: str, ids: list[str], judge: str = "qwen") -> tuple[list[int], int]:
    """1 or 0 per id. No row is 0. An item this judge gave no verdict on takes the other judge's, and is counted."""
    by = {r["query_id"]: r for r in judged if r["system"] == system}
    out, fallback = [], 0
    for q in ids:
        r = by.get(q)
        if r is None:
            out.append(0)
            continue
        v = r[judge]
        if v is None:
            fallback += 1
            v = r["haiku" if judge == "qwen" else "qwen"]
        out.append(1 if v else 0)
    return out, fallback


def h8(new: list[int], old: list[int]) -> dict:
    k_new, n_new, k_old, n_old = sum(new), len(new), sum(old), len(old)
    p = stats.fisher_exact_greater(k_new, n_new, k_old, n_old)
    return {"new_right": k_new, "n_new": n_new, "new_share": round(k_new / max(1, n_new), 4), "new_ci95": [round(x, 4) for x in stats.wilson(k_new, n_new)],
            "old_right": k_old, "n_old": n_old, "old_share": round(k_old / max(1, n_old), 4), "old_ci95": [round(x, 4) for x in stats.wilson(k_old, n_old)],
            "p_one_sided": p, "met": p < 0.05}


def h9(trained: list[int], base: list[int]) -> dict:
    mc = stats.mcnemar_exact(trained, base)
    boot = stats.paired_bootstrap(trained, base) if trained else {"diff": 0.0, "low": 0.0, "high": 0.0}
    return {"n": mc["n"], "trained_right": sum(trained), "base_right": sum(base), "trained_only": mc["a_only"], "base_only": mc["b_only"],
            "p_one_sided": mc["p_one_sided"], "p_two_sided": mc["p_two_sided"], "diff": round(boot["diff"], 4),
            "ci95": [round(boot["low"], 4), round(boot["high"], 4)], "met": mc["p_one_sided"] < 0.05}


def ratio_bootstrap(a: list[int], b: list[int], n: int = 10000, seed: int = config.SEED) -> dict:
    """sum(a) / sum(b) over the same questions, with a 95% interval from resampling the questions."""
    if not a or not sum(b):
        return {"ratio": None, "low": None, "high": None}
    rng, m, vals = random.Random(seed), len(a), []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        sb = sum(b[i] for i in idx)
        vals.append(sum(a[i] for i in idx) / sb if sb else float("inf"))
    vals.sort()
    return {"ratio": round(sum(a) / sum(b), 4), "low": round(vals[int(0.025 * n)], 4), "high": round(vals[int(0.975 * n) - 1], 4)}


def behaviour(rows: dict[str, dict], ids: list[str]) -> dict:
    mine = [rows[q] for q in ids if finished(rows.get(q))]
    return {"finished": len(mine), "answered_by": dict(Counter(r.get("by") or "nobody" for r in mine)), "ends": dict(Counter(str(r.get("end", "")).split(":")[0] for r in mine)),
            **{k: sum(bool(r.get(k)) for r in mine) for k in ("gold_found", "gold_read", "gold_noted", "evidence_noted")}}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--sealed", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--trained", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    judged = json.loads(Path(a.judge).read_text(encoding="utf-8"))["rows"]
    sealed = json.loads(Path(a.sealed).read_text(encoding="utf-8"))["rows"]
    old_ids = sorted({r["query_id"] for r in sealed if r["system"] == OLD}, key=int)
    base = {r["query_id"]: r for r in jsonl(Path(a.base) / "results.jsonl")}
    trained = {r["query_id"]: r for r in jsonl(Path(a.trained) / "results.jsonl")}
    launched = list(dict.fromkeys(r["query_id"] for r in jsonl(Path(a.base) / "launched.jsonl")))
    done = [q for q in launched if finished(base.get(q))]
    both = [q for q in done if finished(trained.get(q))]
    out: dict = {"N": len(launched), "base_finished": len(done), "trained_finished": len(both)}
    for judge, key in (("qwen", "primary"), ("haiku", "second")):
        new, fb_new = labels(judged, "base_fresh", launched, judge)
        old, fb_old = labels(sealed, OLD, old_ids, judge)
        t, fb_t = labels(judged, "trained_fresh", done, judge)
        b, fb_b = labels(judged, "base_fresh", done, judge)
        out[key] = {"H8": h8(new, old), "H9": h9(t, b), "fallback_labels": {"base_fresh": fb_new, "old": fb_old, "trained_fresh": fb_t}}
    keep = [i for i, q in enumerate(done) if q in set(both)]
    t, _ = labels(judged, "trained_fresh", done)
    b, _ = labels(judged, "base_fresh", done)
    out["H8"], out["H9"] = out["primary"]["H8"], out["primary"]["H9"]
    out["sensitivity"] = {"H9_both_finished": h9([t[i] for i in keep], [b[i] for i in keep]), "H8_second_judge": out["second"]["H8"],
                          "H9_second_judge": out["second"]["H9"]}
    ref, _ = labels(judged, "reference", launched)
    new, _ = labels(judged, "base_fresh", launched)
    pairs = [(r["qwen"], r["haiku"]) for r in judged if r["qwen"] is not None and r["haiku"] is not None]
    out["exploratory"] = {"reference_right_on_N": sum(ref), "reference_share_on_N": round(sum(ref) / max(1, len(ref)), 4),
                          "new_over_reference": ratio_bootstrap(new, ref),
                          "judges_agree": round(sum(x == y for x, y in pairs) / max(1, len(pairs)), 4),
                          "base_fresh": behaviour(base, launched), "trained_fresh": behaviour(trained, done)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
