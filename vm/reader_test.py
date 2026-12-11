"""vm/reader_test.py: can the 4B model read? Pages with known labels, before the reader is trusted with a question (VM).

    python vm/reader_test.py --model base --cases runs/bcplus/reader_cases.jsonl --out runs/eval/reader_test

Every case is a page and the search that found it, on a dev question (scripts/reader_cases.py). For each prompt the test
counts how often a page that holds the answer gets a note with the answer in it, how often other pages are turned down,
and how often they are given an answer they cannot have. The rule for the choice was written before the first run:
  - the prompt that finds the answer on the most answer pages wins; within three points, the one with fewer false answers;
  - the notes are used only if the winner finds at least half of the answers and turns down at least a third of the other
    pages. Otherwise the searcher gets the best passage of each page instead of a note.
Output: counts (printed), choice.json, and every reply in replies.jsonl, which stays in runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_reading import Server  # noqa: E402

from qrkit import answers, config, reading, template  # noqa: E402
from qrkit.browser import passages  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402

CLOSE_CALL, LEAST_FOUND, LEAST_TURNED_DOWN = 0.03, 0.50, 1 / 3


def holds(text: str, answer: str) -> bool:
    return f" {answers.normalize_answer(answer)} " in f" {answers.normalize_answer(text)} "


def score(cases: list[dict], notes: list[dict], gold_answers: dict[str, str]) -> dict:
    """The counts for one prompt. `found` means the note on an answer page names the answer and does not reject the page."""
    by = defaultdict(list)
    for c, n in zip(cases, notes):
        by[c["label"]].append((c, n))
    share = lambda xs: round(sum(xs) / max(1, len(xs)), 4)  # noqa: E731
    gold = by["gold"]
    return {"n": {k: len(v) for k, v in by.items()},
            "found": share([n["match"] != "none" and holds(f"{n['facts']} {n['answer']}", gold_answers[c["query_id"]]) for c, n in gold]),
            "answer_line": share([holds(n["answer"], gold_answers[c["query_id"]]) for c, n in gold]),
            "gold_kept": share([n["match"] != "none" for _, n in gold]), "evidence_kept": share([n["match"] != "none" for _, n in by["evidence"]]),
            "other_turned_down": share([n["match"] == "none" for _, n in by["other"]]), "other_strong": share([n["match"] == "strong" for _, n in by["other"]]),
            "false_answer": share([bool(n["answer"]) for _, n in by["other"]])}


def choose(scores: dict[str, dict]) -> dict:
    """The rule above."""
    best = max(s["found"] for s in scores.values())
    close = [k for k, s in scores.items() if s["found"] >= best - CLOSE_CALL]
    winner = min(close, key=lambda k: (scores[k]["false_answer"], -scores[k]["found"]))
    ok = scores[winner]["found"] >= LEAST_FOUND and scores[winner]["other_turned_down"] >= LEAST_TURNED_DOWN
    return {"winner": winner, "passes": ok, "reader_prompt": winner if ok else "passage"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", default="runs/bcplus/reader_cases.jsonl")
    ap.add_argument("--out", default="runs/eval/reader_test")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--corpus", default=config.VM_CORPUS_GLOB)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = {x["query_id"]: x for x in map(json.loads, (config.RUNS / "bcplus" / "eval_items.jsonl").read_text(encoding="utf-8").splitlines())}
    cases = [json.loads(x) for x in Path(a.cases).read_text(encoding="utf-8").splitlines() if x.strip()]
    corpus, ranker = Corpus([Path(p) for p in sorted(glob.glob(os.path.expanduser(a.corpus)))]), passages.Ranker.load()
    template.tokenizer()  # loaded once, before the threads ask for it
    server, scores = Server(f"http://127.0.0.1:{a.port}", a.model, dict(reading.GENERAL)), {}
    for name in reading.READER_PROMPTS:
        t0, before = time.time(), dict(server.used)
        settings = dataclasses.replace(reading.Settings(), reader_prompt=name)
        talks = [reading.Reader(server, corpus, ranker, items[c["query_id"]]["question"], settings, "test").talk(c["docid"], c["query"])[1] for c in cases]
        prepared = time.time() - t0
        replies = server.replies(talks, thinking=False, max_tokens=settings.note_tokens, role="reader", seed=f"test:{name}")
        notes = [reading.parse_note(r) for r in replies]
        scores[name] = score(cases, notes, {q: x["answer"] for q, x in items.items()}) | {
            "empty": sum(not r.strip() for r in replies), "seconds": round(time.time() - t0 - prepared, 1),
            "tokens_per_page": round((server.used["reader_prompt"] - before.get("reader_prompt", 0)) / len(cases)),
            "tokens_per_note": round((server.used["reader_new"] - before.get("reader_new", 0)) / len(cases))}
        with (out / "replies.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            for c, r, n in zip(cases, replies, notes):
                f.write(json.dumps({"model": a.model, "prompt": name, **c, "reply": r, "note": n}, ensure_ascii=False) + "\n")
        print(f"  {name}: {json.dumps(scores[name])}", flush=True)
    choice = choose(scores) | {"model": a.model, "scores": scores}
    (out / f"choice_{a.model}.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(f"  choice: {choice['reader_prompt']} (winner {choice['winner']}, passes {choice['passes']})", flush=True)


if __name__ == "__main__":
    main()
