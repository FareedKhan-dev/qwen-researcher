"""scripts/analyze.py: the sealed tests on the test split (notes/hypotheses.md sections 8 and 9).

  analyze.py --judge runs/judge/test.json --base DIR --trained DIR [--out runs/analysis/main.json]

N is the number of questions the base run launched (its launched.jsonl; amendment 1). Every launched question
runs to its own limits, so a question without a finished row (a crash, a server error) is scored
unanswered, and counted. Labels are the primary
judge's (Qwen3.8-27B; H4 was met); an item it returned no verdict on takes the second judge's label, and
those items are counted. Prints numbers only (no BC+ text) and writes the full result as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import agent, config, stats  # noqa: E402

UNFINISHED = ("box closed", "server error", "crash")


def rows(d: str) -> dict[str, dict]:
    return {r["query_id"]: r | {"end": agent.settled_end(r)} for r in (json.loads(x) for x in (
        Path(d) / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}


def launched(d: str) -> list[str]:
    """The base run's launched ids, N by the sealed rule; older runs without the record use their rows."""
    f = Path(d) / "launched.jsonl"
    if not f.exists():
        return list(rows(d))
    return list(dict.fromkeys(json.loads(x)["query_id"] for x in f.read_text(encoding="utf-8").splitlines() if x.strip()))


def finished(r: dict | None) -> bool:
    return r is not None and not r["end"].startswith(UNFINISHED)


def labels(judged: list[dict], system: str, ids: list[str], judge_name: str = "qwen") -> tuple[list[int], int]:
    by = {r["query_id"]: r for r in judged if r["system"] == system}
    out, fallback = [], 0
    for q in ids:
        r = by.get(q)
        if r is None:
            out.append(0)
            continue
        v = r[judge_name]
        if v is None:
            fallback += 1
            v = r["haiku" if judge_name == "qwen" else "qwen"]
        out.append(1 if v else 0)
    return out, fallback


def wilcoxon_one_sided_less(a: list[float], b: list[float]) -> dict:
    """H3: a below b. stats.wilcoxon_signed_rank is two-sided; the lower tail of its z is the one-sided p."""
    w = stats.wilcoxon_signed_rank(a, b)
    w["p_one_sided_less"] = 0.5 * math.erfc(-w["z"] / math.sqrt(2)) if w["n"] else 1.0
    return w


def ratio_bootstrap(a: list[int], b: list[int], n: int = 10000, seed: int = config.SEED) -> dict:
    rng = random.Random(seed)
    m = len(a)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        sb = sum(b[i] for i in idx)
        vals.append(sum(a[i] for i in idx) / sb if sb else float("inf"))
    vals.sort()
    return {"ratio": sum(a) / max(1, sum(b)), "low": vals[int(0.025 * n)], "high": vals[int(0.975 * n) - 1]}


def h1_block(t: list[int], b: list[int]) -> dict:
    mc = stats.mcnemar_exact(t, b)
    boot = stats.paired_bootstrap(t, b)
    return {"n": mc["n"], "trained_correct": sum(t), "base_correct": sum(b), "trained_only": mc["a_only"],
            "base_only": mc["b_only"], "p_one_sided": mc["p_one_sided"], "p_two_sided": mc["p_two_sided"],
            "diff": round(boot["diff"], 4), "ci95": [round(boot["low"], 4), round(boot["high"], 4)],
            "met": mc["p_one_sided"] < 0.05,
            "detectable_gain_if_20_or_30_percent_differ": [round(g, 4) if (g := stats.detectable_gain(mc["n"], d)) else None
                                                           for d in (0.2, 0.3)]}


def behaviour(rs: dict[str, dict], ids: list[str]) -> dict:
    have = [rs[q] for q in ids if q in rs]
    calls = Counter()
    for r in have:
        calls.update(r.get("calls") or {})
    k = max(1, len(have))
    return {"rows": len(have), "ends": dict(Counter(r["end"].split(":")[0] for r in have)),
            "mean_calls": {t: round(c / k, 2) for t, c in sorted(calls.items())},
            "mean_turns": round(sum(len(r["turns"]) for r in have) / k, 2),
            "mean_generated_tokens": round(sum(r["generated_tokens"] for r in have) / k),
            "mean_seconds": round(sum(r["seconds"] for r in have) / k, 1),
            "opened_gold_or_evidence": sum(bool(r.get("target_opened")) for r in have),
            "searched_into_gold_or_evidence": sum(bool(r.get("target_searched")) for r in have)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--trained", required=True)
    ap.add_argument("--out", default=str(config.RUNS / "analysis" / "main.json"))
    a = ap.parse_args()
    judged = json.loads(Path(a.judge).read_text(encoding="utf-8"))["rows"]
    base, trained = rows(a.base), rows(a.trained)
    ids = sorted(launched(a.base), key=int)  # N = launched by the base run
    t, t_fb = labels(judged, "trained", ids)
    b, b_fb = labels(judged, "base", ids)
    ref, r_fb = labels(judged, "reference", ids)
    # a question without a finished row (never launched, stopped, or lost to an error) counts as unanswered
    t = [x if finished(trained.get(q)) else 0 for x, q in zip(t, ids)]
    b = [x if finished(base.get(q)) else 0 for x, q in zip(b, ids)]
    out = {"N": len(ids), "label_fallbacks": {"trained": t_fb, "base": b_fb, "reference": r_fb},
           "unfinished": {"base": sum(not finished(base.get(q)) for q in ids),
                          "trained": sum(not finished(trained.get(q)) for q in ids)},
           "accuracy": {}}
    for name, v in (("base", b), ("trained", t), ("reference", ref)):
        lo, hi = stats.wilson(sum(v), len(v))
        out["accuracy"][name] = {"correct": sum(v), "of": len(v), "acc": round(sum(v) / len(v), 4),
                                 "wilson95": [round(lo, 4), round(hi, 4)]}
    out["H1"] = h1_block(t, b)
    to = [1 if trained.get(q, {}).get("target_opened") else 0 for q in ids]
    bo = [1 if base.get(q, {}).get("target_opened") else 0 for q in ids]
    mc2 = stats.mcnemar_exact(to, bo)
    out["H2"] = {"trained_opened": sum(to), "base_opened": sum(bo), "p_one_sided": mc2["p_one_sided"],
                 "p_two_sided": mc2["p_two_sided"], "met": mc2["p_one_sided"] < 0.05}
    both = [q for q in ids if finished(base.get(q)) and finished(trained.get(q))]
    w = wilcoxon_one_sided_less([trained[q]["generated_tokens"] for q in both], [base[q]["generated_tokens"] for q in both])
    out["H3"] = {"pairs": len(both), "trained_median": statistics.median(trained[q]["generated_tokens"] for q in both) if both else None,
                 "base_median": statistics.median(base[q]["generated_tokens"] for q in both) if both else None,
                 "z": round(w["z"], 4), "p_one_sided": w["p_one_sided_less"], "p_two_sided": w["p"],
                 "met": w["p_one_sided_less"] < 0.05}
    rb = ratio_bootstrap(t, ref)
    out["H5_exploratory"] = {"ratio": round(rb["ratio"], 4), "ci95": [round(rb["low"], 4), round(rb["high"], 4)],
                             "met": rb["ratio"] >= 0.8}
    th, _ = labels(judged, "trained", ids, "haiku")
    bh, _ = labels(judged, "base", ids, "haiku")
    th = [x if finished(trained.get(q)) else 0 for x, q in zip(th, ids)]
    bh = [x if finished(base.get(q)) else 0 for x, q in zip(bh, ids)]
    keep = [i for i, q in enumerate(ids) if q in both]
    out["sensitivity"] = {"H1_both_finished": h1_block([t[i] for i in keep], [b[i] for i in keep]) if keep else None,
                          "H1_second_judge": h1_block(th, bh)}
    out["behaviour"] = {"base": behaviour(base, ids), "trained": behaviour(trained, ids)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
