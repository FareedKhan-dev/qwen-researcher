"""vm/why_writer.py: what the writer had in front of it (VM, counts only).

    python vm/why_writer.py runs/eval/base_reading

For each question that went to the writer: does a note name the right answer, at which place of the writer's list, how many
different answers compete with it, and how often each is named. Matching is by the strict rule of qrkit/answers.py.
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qrkit import answers, config  # noqa: E402

items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
rows = [json.loads(x) for x in open(f"{sys.argv[1]}/results.jsonl", encoding="utf-8") if x.strip()]
norm = answers.normalize_answer
tot = Counter()
for r in rows:
    if r["by"] != "writer":
        continue
    a = items[r["query_id"]]["answer"]
    rank = {"strong": 0, "some": 1}
    kept = sorted((n for n in r["notes"] if n["match"] in rank), key=lambda n: (rank[n["match"]], not n["answer"], n["search"]))[:40]
    holds = lambda t: f" {norm(a)} " in f" {norm(t)} "  # noqa: E731
    in_line = [i for i, n in enumerate(kept, 1) if n["answer"] and (holds(n["answer"]) or answers.rule_match(n["answer"], a))]
    in_facts = [i for i, n in enumerate(kept, 1) if holds(f"{n['title']} {n['facts']}")]
    named = Counter(norm(n["answer"]) for n in kept if n["answer"])
    mine = sum(v for k, v in named.items() if holds(k) or answers.rule_match(k, a))
    final = r["answer"].lower().split("exact answer")[-1].split("\n")[0]
    ok = holds(final) or answers.rule_match(final.strip(" :*"), a)
    gold = set(items[r["query_id"]]["gold"])
    gold_place = [i for i, n in enumerate(kept, 1) if n["docid"] in gold]
    gold_kind = [n["match"] + ("+answer" if n["answer"] else "") for n in kept if n["docid"] in gold]
    tot.update(n=1, line=bool(in_line), facts=bool(in_facts), right=ok, gold_listed=bool(gold_place))
    print(r["query_id"].rjust(5), "writer right" if ok else "writer wrong", f"| notes listed {len(kept):2d}, different answers {len(named):2d}, right one named {mine} times (most named: {max(named.values(), default=0)})",
          f"| first note with it: answer line {in_line[0] if in_line else '-'}, title or facts {in_facts[0] if in_facts else '-'}", f"| gold pages at {gold_place[:4]} {gold_kind[:4]}")
print(dict(tot))
