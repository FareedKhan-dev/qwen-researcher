"""scripts/judge_calibration.py: H4, both judges against OpenResearcher's GPT-4.1 verdicts.

  judge_calibration.py probe        3 outputs to the Qwen judge (stage "probe"); shows the verdicts parse
  judge_calibration.py run [--n 300]  the first N ids of the sealed permutation, both judges

Reads OpenResearcher-30B's published BC+ outputs (`evaluated.jsonl`: the question, the final message
`gen_output`, the gold answer and GPT-4.1's verdict `correct`). The first 300 ids of the sealed permutation
are the front of the test split, so these labels also serve the reference arm. Writes
runs/judge/calibration.json with ids and labels only (the canary rule) and prints the summary. H4: the
primary judge agrees with GPT-4.1 on at least 95%; otherwise Claude Haiku 5.5 becomes primary (sealed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import bcplus, clients, config, judge  # noqa: E402

LOG = config.RAW / "or_evallogs" / "browsecomp_plus" / "OpenResearcher_30B_A3B" / "evaluated.jsonl"
OUT = config.RUNS / "judge" / "calibration.json"


def items(n: int) -> tuple[list[tuple[str, str, str, str]], dict[str, bool]]:
    rows = {str(r["qid"]): r for r in (json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines() if x.strip())}
    chosen, gpt = [], {}
    for qid in bcplus.permutation():
        r = rows.get(qid)
        if r is None or not isinstance(r.get("correct"), bool):
            continue
        chosen.append((qid, r["question"], r.get("gen_output") or "", r["correct_answer"]))
        gpt[qid] = r["correct"]
        if len(chosen) == n:
            break
    return chosen, gpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("probe", "run"))
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    store = clients.Store()
    qwen = clients.QwenClient(store)
    if a.mode == "probe":
        chosen, gpt = items(3)
        got = judge.qwen_verdicts(qwen, chosen, role="probe", run="calibration_probe")
        for qid, _, _, _ in chosen:
            print(f"  id {qid:>4}  gpt-4.1 {str(gpt[qid]):<5}  qwen {str(got[qid]['correct']):<5}  ok {got[qid]['ok']}")
        print(f"  credits spent so far: {store.spent('qwen'):.1f}")
        return

    chosen, gpt = items(a.n)
    print(f"  {len(chosen)} outputs; GPT-4.1 marked {sum(gpt.values())} correct", flush=True)
    q = judge.qwen_verdicts(qwen, chosen, role="calibration", run="calibration")
    h = judge.claude_verdicts(clients.ClaudeClient(store), chosen, role="judge", run="calibration")
    rows = [{"query_id": qid, "gpt41": gpt[qid], "qwen": q[qid]["correct"], "haiku": h.get(qid, {}).get("correct")}
            for qid, _, _, _ in chosen]
    summary = {"n": len(rows), "no_verdict": {"qwen": sum(r["qwen"] is None for r in rows),
                                              "haiku": sum(r["haiku"] is None for r in rows)}}
    for name in ("qwen", "haiku"):
        both = [r for r in rows if r[name] is not None]
        summary[f"{name}_vs_gpt41"] = judge.agreement([r[name] for r in both], [r["gpt41"] for r in both])
    both = [r for r in rows if r["qwen"] is not None and r["haiku"] is not None]
    summary["qwen_vs_haiku"] = judge.agreement([r["qwen"] for r in both], [r["haiku"] for r in both])
    # a no-verdict counts against the judge: agreement over all n, not only the items it labelled
    agree_all = sum(r["qwen"] == r["gpt41"] for r in rows) / len(rows)
    summary["h4"] = {"qwen_agreement_all_items": round(agree_all, 4), "threshold": 0.95, "met": agree_all >= 0.95,
                     "primary_judge": "Qwen3.8-27B" if agree_all >= 0.95 else "Claude Haiku 5.5"}
    summary["spent"] = {"qwen_credits_total": round(store.spent("qwen"), 1),
                        "claude_usd_total": round(store.spent("claude"), 4)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
