"""scripts/settle_disputes.py: a third judge for the answers the two judges disagree on (sealed, section 7).

  settle_disputes.py [NAME] [--show]

Reads runs/judge/NAME.json (default "test"). Every row where the two judges differ, or where one gave no
verdict, goes to Claude Sonnet 5.5 with the same grader text, thinking on. The list is shuffled and a
request holds only the question, the final message and the gold answer, so the third judge never knows
which system wrote it. Stage "dispute", sub-cap $3. Writes runs/judge/adjudicated.json with one row per
dispute: system, query id, the three labels. The result feeds one sensitivity row, never the main test.
--show prints, per dispute, only the system's short answer line and the gold answer, for my own reading.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import clients, config, judge, released  # noqa: E402

ITEMS = config.RUNS / "bcplus" / "eval_items.jsonl"
OR_LOG = config.RAW / "or_evallogs" / "browsecomp_plus" / "OpenResearcher_30B_A3B" / "evaluated.jsonl"
EVAL = config.RUNS / "vm" / "phase_c" / "runs_eval"
RESULTS = {"base": EVAL / "base_test" / "results.jsonl", "trained": EVAL / "trained_test" / "results.jsonl",
           "base_last": EVAL / "base_forced" / "results.jsonl", "trained_last": EVAL / "trained_forced" / "results.jsonl"}
SHUFFLE_SEED = 20261213


def disputes(rows: list[dict]) -> list[dict]:
    """The rows on which the two judges do not give the same verdict."""
    return [r for r in rows if r["qwen"] is None or r["haiku"] is None or r["qwen"] != r["haiku"]]


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def final_messages() -> dict[tuple[str, str], str]:
    """(system, query id) -> the final message that system wrote."""
    out = {(s, r["query_id"]): r.get("answer") or "" for s, p in RESULTS.items() if p.exists() for r in lines(p)}
    return out | {("reference", str(r["qid"])): r.get("gen_output") or "" for r in lines(OR_LOG)}


def settle(client, work: list[tuple[str, str, str, str, str]]) -> list[dict]:
    """work holds (system, query id, question, final message, gold). One request each, in a shuffled order."""
    work = list(work)
    random.Random(SHUFFLE_SEED).shuffle(work)
    out = []
    for system, qid, question, message, gold in work:
        rep = client.chat(config.SONNET, "", [{"role": "user", "content": judge.prompt(question, message, gold)}],
                          role="dispute", run="disputes", max_tokens=8192, thinking=True)
        out.append({"system": system, "query_id": qid, "correct": judge.verdict(rep.text) if rep.ok else None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="test")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    rows = disputes(json.loads((config.RUNS / "judge" / f"{a.name}.json").read_text(encoding="utf-8"))["rows"])
    items = {x["query_id"]: x for x in lines(ITEMS)}
    said = final_messages()
    print(f"  {len(rows)} disputes")
    if a.show:
        for r in rows:
            short = released.exact_answer(said[(r["system"], r["query_id"])]) or "(no answer line)"
            print(f"  {r['query_id']:>5}  qwen {r['qwen']}  haiku {r['haiku']}  said: {short[:120]}  |  gold: {items[r['query_id']]['answer'][:120]}")
        return
    store = clients.Store()
    got = settle(clients.ClaudeClient(store), [(r["system"], r["query_id"], items[r["query_id"]]["question"],
                                                said[(r["system"], r["query_id"])], items[r["query_id"]]["answer"]) for r in rows])
    both = {(r["system"], r["query_id"]): r for r in rows}
    out = [g | {"qwen": both[(g["system"], g["query_id"])]["qwen"], "haiku": both[(g["system"], g["query_id"])]["haiku"]} for g in got]
    out.sort(key=lambda r: (r["system"], int(r["query_id"])))
    (config.RUNS / "judge" / "adjudicated.json").write_text(json.dumps({"rows": out}, indent=1), encoding="utf-8")
    for r in out:
        print(f"  {r['system']:<10}{r['query_id']:>5}  qwen {r['qwen']}  haiku {r['haiku']}  third {r['correct']}")
    print(f"  spent on this stage: ${store.spent('claude', 'dispute'):.4f}")


if __name__ == "__main__":
    main()
