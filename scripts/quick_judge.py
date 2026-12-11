"""scripts/quick_judge.py: the sealed judge on a run that is still going, next to the sealed test on the same questions.

    .venv/Scripts/python.exe scripts/quick_judge.py RUN_DIR [RUN_DIR ...]

Only Qwen3.8-27B, the primary judge, and only for a look: the counts that are reported come from judge_runs.py, where both
judges grade everything in one shuffled batch. Requests that were sent before come from the cache at no cost. Prints counts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import clients, config, judge  # noqa: E402


def main() -> None:
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    sealed: dict[str, dict[str, bool]] = {}
    for r in json.loads((config.RUNS / "judge" / "test.json").read_text(encoding="utf-8"))["rows"]:
        sealed.setdefault(r["system"], {})[r["query_id"]] = bool(r["qwen"])
    reference = {str(r["qid"]): bool(r.get("correct")) for r in (json.loads(x) for x in (
        config.RAW / "or_evallogs" / "browsecomp_plus" / "OpenResearcher_30B_A3B" / "evaluated.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    store = clients.Store()
    client = clients.QwenClient(store)
    for run in sys.argv[1:]:
        rows = [json.loads(x) for x in (Path(run) / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        work = [(r["query_id"], items[r["query_id"]]["question"], r["answer"], items[r["query_id"]]["answer"]) for r in rows if (r.get("answer") or "").strip()]
        got = judge.qwen_verdicts(client, work, role="judge", run="quick")
        right = {r["query_id"]: bool(got.get(r["query_id"], {}).get("correct")) for r in rows}
        print(f"  {Path(run).name}: {sum(right.values())} right of {len(rows)} finished ({sum(right.values()) / max(1, len(rows)):.0%})")
        by = {}
        for r in rows:
            by.setdefault(f"answered by the {r.get('by') or 'nobody'}", []).append(right[r["query_id"]])
        print("    " + ", ".join(f"{k}: {sum(v)} of {len(v)}" for k, v in by.items()))
        used = [q for q in right if q in sealed["base"]]
        if used:
            print(f"    on the {len(used)} questions of the sealed test among them: now {sum(right[q] for q in used)}, sealed base {sum(sealed['base'][q] for q in used)}, "
                  f"sealed trained {sum(sealed['trained'][q] for q in used)}, OpenResearcher-30B {sum(reference[q] for q in used)}; "
                  f"won {sum(right[q] and not sealed['base'][q] for q in used)}, lost {sum(sealed['base'][q] and not right[q] for q in used)} against the sealed base")
        dev = [q for q in right if q not in sealed["base"]]
        if dev:
            print(f"    on {len(dev)} dev questions: now {sum(right[q] for q in dev)}, OpenResearcher-30B {sum(reference[q] for q in dev)}")
        seen = [r for r in rows if r.get("gold_noted")]
        print(f"    an answer page was noted on {len(seen)}, and {sum(right[r['query_id']] for r in seen)} of those are right")
    print(f"  judge credits so far {store.spent('qwen', 'judge'):.1f}, all credits {store.spent('qwen'):.1f}")


if __name__ == "__main__":
    main()
