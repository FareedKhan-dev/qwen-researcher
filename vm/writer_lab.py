"""vm/writer_lab.py: other ways to make the last decision, on runs that are already finished (VM).

    python vm/writer_lab.py --run runs/eval/base_reading --model base --out runs/eval/writer_lab_base

Searching and reading are the expensive part, and their records hold every note and the searcher's whole context. So the
last step can be repeated in many ways for little. For every question of the run:
  writer_k   five answers from the notes in a fresh context, as the harness does it once
  last_k     five answers of the searcher in its own context, told that no calls are left
  check      every candidate the notes or those answers name, checked against the question's clues in a context of its
             own with the notes that speak for it: how many clues are confirmed, how many contradicted
  pages      answers from the text of the eight best pages, with the other notes beside it
  close      the twelve best pages read a second time, each alone: what would be the answer here, how many clues hold
  duel       the nine best pages compared in pairs, then answers from the three pages with the most wins
  top3       the same without the comparison: the first three pages of the list in full
  triples    three answers, from pages 1 to 3, 4 to 6 and 7 to 9
Which of them to use, and how to combine them, is decided on the laptop from the graded answers. The output holds answers
about benchmark questions: it stays in runs/ (git-ignored). Counts are printed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_reading  # noqa: E402

from qrkit import agent, answers, config, reading, template  # noqa: E402
from qrkit.browser import passages  # noqa: E402
from qrkit.browser.backend import Corpus, parse_page  # noqa: E402

LAST_WORDS = "I have no calls left, so I answer now with the candidate that fits the clues best.\n</think>\n\nExplanation:"
_EXACT = re.compile(r"exact answer\W*:\s*(.+)", re.IGNORECASE)
CHECK_SYSTEM = ("You check one candidate answer to a hard question. The question describes its subject through clues. Use only the notes, "
                "and say so when they are silent on a clue.")
CHECK_TASK = (
    "Question: {question}\n\nCandidate answer: {candidate}\n\nNotes from pages:\n{notes}\n\n"
    "Go through the clues of the question one by one. For each, say whether the notes confirm it for this candidate, contradict it, or do not say. "
    "Then finish with exactly two lines:\nConfirmed: the number of clues the notes confirm\nContradicted: the number of clues they contradict")


def exact(text: str) -> str:
    """The short answer in a final message."""
    m = _EXACT.search(text or "")
    return m.group(1).split("\n")[0].strip().strip("*").strip() if m else ""


def numbers(text: str) -> tuple[int, int]:
    """(confirmed, contradicted) from a check; a reply without them counts as nothing found."""
    got = [re.findall(rf"{w}\W*:\W*(\d+)", text or "", flags=re.IGNORECASE) for w in ("confirmed", "contradicted")]
    return tuple(int(g[-1]) if g else 0 for g in got)


def field(text: str, name: str) -> str:
    m = re.search(rf"{name}\W*:\s*(.+)", text or "", flags=re.IGNORECASE)
    value = m.group(1).split("\n")[0].strip().strip("*").strip() if m else ""
    return "" if reading._NOTHING.match(value) else value


def candidates(notes: list[dict], drafts: list[str], most: int = 8) -> list[str]:
    """Different answers by how often they are named: in notes (strong ones count twice) and in drafts."""
    weight, name = Counter(), {}
    for text, w in [(n["answer"], 2 if n["match"] == "strong" else 1) for n in notes if n["answer"]] + [(exact(d), 2) for d in drafts]:
        key = answers.normalize_answer(text)
        if key and len(key.split()) <= 15:
            weight[key] += w
            name.setdefault(key, text)
    return [name[k] for k, _ in weight.most_common(most)]


def speaking_for(candidate: str, notes: list[dict], most: int = 14) -> str:
    """The notes that name the candidate first, then the strongest of the others, which may speak against it."""
    key = answers.normalize_answer(candidate)
    names = lambda n: key in answers.normalize_answer(f"{n['title']} {n['facts']} {n['answer']}")  # noqa: E731
    kept = sorted((n for n in notes if n["match"] != "none"), key=lambda n: (not names(n), n["match"] != "strong"))[:most]
    return "\n".join(f"- {n['title'][:100]}: {n['facts']}" for n in kept) or "- none"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--drafts", type=int, default=5)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--ways", default="writer,last,check,pages,close")
    ap.add_argument("--only-writer", action="store_true", help="only the questions the searcher did not answer")
    ap.add_argument("--corpus", default=config.VM_CORPUS_GLOB)
    a = ap.parse_args()
    run, out, t0 = Path(a.run), Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    items = {x["query_id"]: x for x in map(json.loads, eval_reading.ITEMS.read_text(encoding="utf-8").splitlines())}
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    path = out / "results.jsonl"
    done = {json.loads(x)["query_id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()} if path.exists() else set()
    tok, use = template.tokenizer(), set(a.ways.split(","))
    corpus, ranker = Corpus([Path(p) for p in sorted(glob.glob(os.path.expanduser(a.corpus)))]), passages.Ranker.load()
    server = eval_reading.Server(f"http://127.0.0.1:{a.port}", a.model, dict(reading.GENERAL), workers=48)
    head = template.encode("<|im_start|>assistant\n<think>\n")

    def searcher_context(qid: str) -> tuple[list[int], str]:
        """The searcher's tokens up to where its next turn would begin, and its last thought."""
        ids = np.load(run / "tokens" / f"{qid}.npy").tolist()
        starts = [i + len(head) for i in range(len(ids) - len(head) + 1) if ids[i] == head[0] and ids[i:i + len(head)] == head]
        last = agent.parse_turn(tok.decode(ids[starts[-2] if starts[-1] == len(ids) and len(starts) > 1 else starts[-1]:], skip_special_tokens=False).split("<|im_end|>")[0])
        return ids[:starts[-1]], last["reasoning"]

    def one(r: dict) -> dict:
        qid, question = r["query_id"], items[r["query_id"]]["question"]
        ids, thought = searcher_context(qid)
        notes = [reading.Note(**n) for n in r["notes"]]
        writer = [reading.write_answer(question, notes, thought, server, f"lab:{qid}:{k}") for k in range(a.drafts)] if "writer" in use else []
        paged = [reading.answer_from_pages(question, notes, server, corpus, ranker, f"lab:{qid}:{k}") for k in range(a.drafts)] if "pages" in use else []
        close = []
        if "close" in use:
            best, talks = reading.best_notes(notes)[:12], []
            for n in best:
                title, body = parse_page(n.docid, corpus.text(n.docid) or "")
                task = reading.CLOSE_TASK.format(question=question, title=title, text=reading.page_for_reader(body, n.facts, question, ranker, 2000))
                talks.append([{"role": "system", "content": reading.READER_SYSTEM}, {"role": "user", "content": task}])
            for n, x in zip(best, server.replies(talks, thinking=False, max_tokens=200, role="reader", seed=f"close:{qid}")):
                close.append({"docid": n.docid, "candidate": field(x, "on this page"), "confirmed": numbers(x)[0], "contradicted": numbers(x)[1], "text": x})
        duel, ranked_docs, wins = [], [], []
        if "duel" in use:
            order, wins = reading.tournament(question, notes, server, corpus, ranker, f"lab:{qid}")
            ranked_docs = [n.docid for n in order]
            duel = [reading.answer_from_pages(question, [], server, corpus, ranker, f"duel:{qid}:{k}", pages=3, page_tokens=2000, ranked=order[:3]) for k in range(a.drafts)]
        best = reading.best_notes(notes)
        top3 = [reading.answer_from_pages(question, [], server, corpus, ranker, f"top3:{qid}:{k}", pages=3, page_tokens=2000, ranked=best[:3])
                for k in range(a.drafts)] if "top3" in use else []
        triples = [reading.answer_from_pages(question, [], server, corpus, ranker, f"triple:{qid}:{k}", pages=3, page_tokens=2000, ranked=best[k:k + 3])
                   for k in (3, 6) if best[k:]] if "triples" in use else []
        last = []
        for k in range(a.drafts if "last" in use else 0):
            got, _, _ = server.complete(ids + template.encode(LAST_WORDS), 700, server.sampling, (template.IM_END, template.ENDOFTEXT), f"last:{qid}:{k}", "last")
            last.append("Explanation:" + tok.decode(got, skip_special_tokens=True))
        pool = candidates(r["notes"], writer + last + paged + ([r["searcher_answer"]] if r["searcher_answer"] else [])) if "check" in use else []
        talks = [[{"role": "system", "content": CHECK_SYSTEM}, {"role": "user", "content": CHECK_TASK.format(question=question, candidate=c, notes=speaking_for(c, r["notes"]))}]
                 for c in pool]
        checks = [server.one(t, False, 700, "check", f"check:{qid}:{i}") for i, t in enumerate(talks)]
        return {"query_id": qid, "by": r["by"], "answer": r["answer"], "writer": writer, "last": last, "pages": paged, "close": close, "duel": duel, "top3": top3, "triples": triples, "order": ranked_docs, "wins": wins,
                "gold_place_before": next((i for i, n in enumerate(reading.best_notes(notes), 1) if n.docid in items[qid]["gold"]), 0),
                "gold_place_after": next((i for i, d in enumerate(ranked_docs, 1) if d in items[qid]["gold"]), 0),
                "checks": [{"candidate": c, "confirmed": numbers(x)[0], "contradicted": numbers(x)[1], "text": x} for c, x in zip(pool, checks)]}

    todo = [r for r in rows if r["query_id"] not in done and r["calls_log"] and not (a.only_writer and r["by"] != "writer")]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool, path.open("a", encoding="utf-8", newline="\n") as f:
        for job in cf.as_completed([pool.submit(one, r) for r in todo]):
            if job.exception():
                print(f"  one question failed: {type(job.exception()).__name__}: {str(job.exception())[:120]}", flush=True)
                continue
            f.write(json.dumps(job.result(), ensure_ascii=False) + "\n")
            f.flush()
    got = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    n = len(got)
    if "duel" in use:
        for name in ("gold_place_before", "gold_place_after"):
            print(f"  {name}: first on {sum(r[name] == 1 for r in got)}, in the first three on {sum(0 < r[name] <= 3 for r in got)}, in the first nine on {sum(0 < r[name] <= 9 for r in got)} of {n}", flush=True)
    print(f"  {n} of {len(rows)} questions, {dict(server.used)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
