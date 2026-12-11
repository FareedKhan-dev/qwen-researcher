"""scripts/decide_last.py: the rule of D36 applied to the lab's drafts, written down before amendment 8 is sealed.

    .venv/Scripts/python.exe scripts/decide_last.py runs/vm/reading2/runs_eval/lab_last

The lab (vm/writer_lab.py) wrote two drafts of each last step on every question of yesterday's run that the searcher left
to the writer. Each draft's short answer is graded once by the sealed judge, Qwen3.8-27B, as the final message
"Exact Answer: ...". A last step's score is its right drafts divided by the drafts per question. Then
qrkit.reading.choose_last_step decides: the best score wins, unless a cheaper step is within 2 of it (notes, then top3,
then tournament). Writes notes/last_step_decision.json, counts only, and prints it. Grades go through the request cache,
stage "reading". No fresh test question is read here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lab_report  # noqa: E402

from qrkit import answers, clients, config, judge, reading  # noqa: E402

DECISION = config.ROOT / "notes" / "last_step_decision.json"
KEYS = {"notes": "writer", "top3": "top3", "tournament": "duel"}  # the harness's name for each last step, the lab's name


def main() -> None:
    lab = Path(sys.argv[1])
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = [json.loads(x) for x in (lab / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    dec10 = [json.loads(x) for x in (config.RUNS / "vm" / "reading" / "runs_eval" / "base_reading" / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    expected = sum(1 for r in dec10 if r["by"] == "writer" and r["calls_log"])  # what vm/writer_lab.py --only-writer takes
    per = {len(r[key]) for r in rows for key in KEYS.values()}
    if len(per) != 1 or not rows:
        sys.exit(f"the lab is incomplete: {len(rows)} rows, drafts per question {sorted(per)}")
    per = per.pop()
    work = {}
    for r in rows:
        for key in KEYS.values():
            for text in r[key]:
                short = lab_report.exact(text)
                norm = answers.normalize_answer(short)
                if norm:
                    wid = f"{r['query_id']}|{norm}"
                    work.setdefault(wid, (wid, items[r["query_id"]]["question"], f"Exact Answer: {short}", items[r["query_id"]]["answer"]))
    store = clients.Store()
    got = judge.qwen_verdicts(clients.QwenClient(store), list(work.values()), role="reading", run="lab")

    def right(qid: str, text: str) -> bool:
        return bool(got.get(f"{qid}|{answers.normalize_answer(lab_report.exact(text))}", {}).get("correct"))

    drafts = {step: sum(right(r["query_id"], t) for r in rows for t in r[key]) for step, key in KEYS.items()}
    score = {step: drafts[step] / per for step in KEYS}
    both = {step: sum(all(right(r["query_id"], t) for t in r[key]) for r in rows) for step, key in KEYS.items()}
    out = {"questions": len(rows), "questions_expected": expected, "drafts_per_question": per, "right_drafts": drafts, "score": score,
           "right_in_every_draft": both, "last_step": reading.choose_last_step(score),
           "rule": "the highest score wins, unless a cheaper last step (notes, then top3, then tournament) is within 2.0 of it",
           "answers_graded": len(work), "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
           "credits": {"reading": round(store.spent("qwen", "reading"), 1), "all": round(store.spent("qwen"), 1)}}
    DECISION.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
