"""scripts/reader_ceiling.py: the reader's test pages read by a larger Qwen model, with the same prompt and the same cut.

    .venv/Scripts/python.exe scripts/reader_ceiling.py [--prompt facts] [--gold 74] [--other 40]

What the larger model cannot find, the 4B model will not find either: the prompt, the cut of long pages or the labels are
then at fault. Dev questions only. Output: counts, runs/data/reader_ceiling.json. The replies stay in the request cache.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vm"))

from reader_test import score  # noqa: E402

from qrkit import clients, config, reading, template  # noqa: E402
from qrkit.browser import passages  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402

OUT = config.RUNS / "data" / "reader_ceiling.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="facts", choices=sorted(reading.READER_PROMPTS))
    ap.add_argument("--gold", type=int, default=74)
    ap.add_argument("--other", type=int, default=40)
    ap.add_argument("--evidence", type=int, default=0)
    a = ap.parse_args()
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    cases = [json.loads(x) for x in (config.RUNS / "bcplus" / "reader_cases.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    cases = [c for label, n in (("gold", a.gold), ("evidence", a.evidence), ("other", a.other)) for c in [c for c in cases if c["label"] == label][:n]]
    corpus, ranker = Corpus(sorted((config.RAW / "bcplus_corpus").rglob("*.parquet"))), passages.Ranker.load()
    settings = dataclasses.replace(reading.Settings(), reader_prompt=a.prompt)
    client = clients.QwenClient(clients.Store())
    template.tokenizer()  # loaded once, before the threads ask for it

    def ask(c: dict) -> str:
        talk = reading.Reader(None, corpus, ranker, items[c["query_id"]]["question"], settings, "").talk(c["docid"], c["query"])[1]
        rep = client.chat(config.Q27B, talk, role="reading", run="reader_ceiling", thinking=False, max_tokens=settings.note_tokens + 60, temperature=0.0)
        return rep.text if rep.ok else ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(ask, cases))
    result = score(cases, [reading.parse_note(r) for r in replies], {q: x["answer"] for q, x in items.items()}) | {"empty": sum(not r.strip() for r in replies)}
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    report[f"{config.short(config.Q27B)} {a.prompt}"] = result
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"  {a.prompt}: {json.dumps(result)}")


if __name__ == "__main__":
    main()
