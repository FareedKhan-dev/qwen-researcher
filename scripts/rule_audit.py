"""scripts/rule_audit.py: how often the training filter's answer rule agrees with the Qwen judge.

  rule_audit.py [--per-side 100]

Filter 5 keeps a released trajectory only when its Exact Answer matches the gold answer by our normalized
rule (`answers.rule_match`). This audit draws, with a fixed seed, 100 trajectories the rule passed and 100 it
failed from the 6,201 that pass filters 1 to 4, and has Qwen3.8-27B grade each final message with the
BrowseComp grader (stage "rule_audit"). Precision is the judge's yes-rate among rule passes; the miss rate
is its yes-rate among rule failures; recall over the whole pool reweights the two by the pool's own counts.
Writes runs/judge/rule_audit.json (ids and labels only).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import clients, config, judge, released  # noqa: E402

OUT = config.RUNS / "judge" / "rule_audit.json"
AUDIT_SEED = 20261211


def texts(wanted: set[tuple[int, int]]) -> dict[tuple[int, int], tuple[str, str]]:
    """(qid, seed) -> (question, final message), reading only the wanted rows of the release."""
    out = {}
    for seed in sorted({s for _, s in wanted}):
        qids = sorted({q for q, s in wanted if s == seed})
        for path in released.seed_files(seed):
            t = pq.read_table(path, columns=["qid", "messages"], filters=[("qid", "in", qids)])
            for row in t.to_pylist():
                msgs = row["messages"]
                question = next(released.text_of(m) for m in msgs if m["role"] == "user")
                if question.startswith("Question: "):
                    question = question[len("Question: "):]
                finals = [released.text_of(m) for m in msgs if m["role"] == "assistant" and m["channel"] == "final"]
                out[(int(row["qid"]), seed)] = (question, finals[-1] if finals else "")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-side", type=int, default=100)
    a = ap.parse_args()
    f = pd.read_parquet(config.RUNS / "data" / "features.parquet")
    st = pd.read_parquet(config.RUNS / "data" / "released_stats.parquet", columns=["qid", "seed", "gold"])
    gold = {(int(q), int(s)): g for q, s, g in zip(st.qid, st.seed, st.gold)}
    pool = f[f.converted & f.exact_answer.notna() & ~f.attached_file & (f.gold_chars <= config.SHORT_ANSWER_CHARS)]
    rng = random.Random(AUDIT_SEED)
    sides = {}
    for name, part in (("rule_yes", pool[pool.correct]), ("rule_no", pool[~pool.correct])):
        keys = sorted((int(q), int(s)) for q, s in zip(part.qid, part.seed))
        sides[name] = rng.sample(keys, a.per_side)
    wanted = set(sides["rule_yes"]) | set(sides["rule_no"])
    txt = texts(wanted)
    missing = wanted - set(txt)
    if missing:
        sys.exit(f"{len(missing)} sampled rows were not found in the release")
    items = [(f"{q}:{s}", txt[(q, s)][0], txt[(q, s)][1], gold[(q, s)]) for q, s in sorted(wanted)]
    store = clients.Store()
    got = judge.qwen_verdicts(clients.QwenClient(store), items, role="rule_audit", run="rule_audit")
    rows = [{"qid": q, "seed": s, "rule": side == "rule_yes", "judge": got[f"{q}:{s}"]["correct"]}
            for side in ("rule_yes", "rule_no") for q, s in sides[side]]
    yes = [r for r in rows if r["rule"] and r["judge"] is not None]
    no = [r for r in rows if not r["rule"] and r["judge"] is not None]
    precision = sum(r["judge"] for r in yes) / max(1, len(yes))
    miss = sum(r["judge"] for r in no) / max(1, len(no))
    n_yes, n_no = int(pool.correct.sum()), int((~pool.correct).sum())
    recall = precision * n_yes / max(1e-9, precision * n_yes + miss * n_no)
    summary = {"pool_rows": len(pool), "pool_rule_yes": n_yes, "pool_rule_no": n_no, "sampled_per_side": a.per_side,
               "seed": AUDIT_SEED, "no_verdict": sum(r["judge"] is None for r in rows),
               "precision": round(precision, 4), "judge_yes_among_rule_no": round(miss, 4),
               "recall_estimated_over_pool": round(recall, 4),
               "credits_spent_total": round(store.spent("qwen"), 1)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
