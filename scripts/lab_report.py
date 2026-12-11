"""scripts/lab_report.py: which way of making the last decision is right most often? (after vm/writer_lab.py)

    .venv/Scripts/python.exe scripts/lab_report.py LAB_DIR

Every different short answer a question got, from any draft or candidate, is graded once by the sealed judge, as the
message "Exact Answer: ...". Then each way of choosing is counted on the same questions. Prints counts. Grades go through
the request cache, stage "reading".
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qrkit import answers, clients, config, judge  # noqa: E402

_EXACT = re.compile(r"exact answer\W*:\s*(.+)", re.IGNORECASE)


def exact(text: str) -> str:
    m = _EXACT.search(text or "")
    return m.group(1).split("\n")[0].strip().strip("*").strip() if m else ""


def confidence(text: str) -> float:
    c = answers.parse_confidence(text or "")
    return 0.0 if c is None else float(c)


def most_named(texts: list[str]) -> str:
    """The short answer most drafts give; on a tie the one stated with the higher confidence."""
    votes, sure, name = Counter(), Counter(), {}
    for t in texts:
        k = answers.normalize_answer(exact(t))
        if k:
            votes[k] += 1
            sure[k] += confidence(t)
            name.setdefault(k, exact(t))
    return name[max(votes, key=lambda k: (votes[k], sure[k]))] if votes else ""


def best_checked(r: dict, kind: str = "checks", against: float = 2.0) -> str:
    """The candidate with the most confirmed clues, each contradicted one counted `against` times."""
    pool = [c for c in r[kind] if c["candidate"]]
    if not pool:
        return ""
    votes = Counter(answers.normalize_answer(exact(t)) for t in r["writer"] + r["last"] + r["pages"])
    return max(pool, key=lambda c: (c["confirmed"] - against * c["contradicted"], votes[answers.normalize_answer(c["candidate"])]))["candidate"]


def ways(r: dict) -> dict[str, str]:
    own = exact(r["answer"]) if r["by"] == "searcher" else ""
    out = {"as the harness did it": exact(r["answer"])}
    for name, key in (("writer", "writer"), ("last word", "last"), ("from the pages", "pages"), ("from the tournament's first three", "duel"), ("from the list's first three", "top3"), ("from pages 4 to 6", "triples")):
        if r.get(key):
            out[f"{name}, first draft"], out[f"{name}, most named"] = exact(r[key][0]), most_named(r[key])
    drafts = r["writer"] + r["last"] + r["pages"] + r.get("duel", []) + r.get("top3", []) + r.get("triples", [])
    out["all drafts, most named"] = most_named(drafts)
    if any(x["checks"] for x in ROWS):
        out["candidates checked, most clues"] = best_checked(r)
    if any(x["close"] for x in ROWS):
        out["second reading, most clues"] = best_checked(r, "close")
    return out | ({f"searcher's answer, else {k}": own or v for k, v in list(out.items())[1:]} if any(x["by"] == "searcher" for x in ROWS) else {})


ROWS: list[dict] = []
DRAFTS = ("writer", "last", "pages", "duel", "top3", "triples")


def main() -> None:
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = [json.loads(x) for x in (Path(sys.argv[1]) / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ROWS.extend(rows)
    chosen = {r["query_id"]: ways(r) for r in rows}
    work, text = {}, {}
    for r in rows:
        for a in [*chosen[r["query_id"]].values(), *[c["candidate"] for c in r["checks"] + r["close"]], *[exact(t) for k in DRAFTS for t in r.get(k, [])]]:
            k = answers.normalize_answer(a)
            if k:
                key = f"{r['query_id']}|{k}"
                text.setdefault(key, a)
                work[key] = (key, items[r["query_id"]]["question"], f"Exact Answer: {text[key]}", items[r["query_id"]]["answer"])
    store = clients.Store()
    got = judge.qwen_verdicts(clients.QwenClient(store), list(work.values()), role="reading", run="lab")
    right = lambda q, a: bool(got.get(f"{q}|{answers.normalize_answer(a)}", {}).get("correct"))  # noqa: E731
    n = len(rows)
    print(f"  {n} questions, {len(work)} different answers graded")
    for w in next(iter(chosen.values())):
        print(f"    {w:58s} {sum(right(q, c[w]) for q, c in chosen.items()):3d}")
    anywhere = sum(any(right(r["query_id"], a) for a in [c["candidate"] for c in r["checks"] + r["close"]] + [exact(t) for k in DRAFTS for t in r.get(k, [])] + [exact(r["answer"])])
                   for r in rows)
    print(f"    {'the right answer is among the candidates':58s} {anywhere:3d}")
    for key in DRAFTS:
        said = [(confidence(t), right(r["query_id"], exact(t))) for r in rows for t in r.get(key, [])]
        if said:
            hi = [ok for c, ok in said if c >= 0.8]
            print(f"    drafts {key}: {sum(ok for _, ok in said)} of {len(said)} right; stated at 80% or more: {sum(hi)} of {len(hi)} right")
    print(f"  credits: stage reading {store.spent('qwen', 'reading'):.1f}, all {store.spent('qwen'):.1f}")


if __name__ == "__main__":
    main()
