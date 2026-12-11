"""vm/eval_reading.py: questions through the second harness (qrkit/reading.py) against a local vLLM server (VM).

    python vm/eval_reading.py --model base --ids runs/eval/used34/launched.jsonl --out runs/eval/base_reading
    python vm/eval_reading.py --model base --split dev --limit 24 --out runs/eval/base_reading_dev --set per_search=8
    python vm/eval_reading.py --model trained --port 8001 --reader-model base --ids runs/eval/base_fresh/launched.jsonl --finished \
        --notes-from runs/eval/base_fresh --out runs/eval/trained_fresh

`--ids` names a file of question ids (with `--finished`, only those its run finished), `--split` takes a split in its sealed
order, after `--skip` of them. `--set` changes one of the harness's
settings, and `--choice` takes the reader prompt that vm/reader_test.py picked. Every launch, result and token row is
written as it happens, and a rerun skips what is finished. The records hold model answers, searches and notes about
benchmark questions: they stay in runs/ (git-ignored) and nothing of them is printed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import glob
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrkit import config, reading, template  # noqa: E402
from qrkit.browser import passages  # noqa: E402
from qrkit.browser.backend import Corpus  # noqa: E402

ITEMS = config.RUNS / "bcplus" / "eval_items.jsonl"
# how a thought that does not end in time is ended: the writer goes on with its answer, the planner with its list
LAST = {"writer": "\n</think>\n\nExplanation:", "planner": "\n</think>\n\n"}


class Server:
    """The served model in its three roles. Prompts go out as token ids, as in the sealed test."""

    def __init__(self, base: str, name: str, sampling: dict, workers: int = 64, client: httpx.Client | None = None):
        self.base, self.name, self.sampling = base, name, sampling
        self.client = client or httpx.Client(limits=httpx.Limits(max_connections=workers + 32, max_keepalive_connections=workers + 32))
        self.pool = cf.ThreadPoolExecutor(max_workers=workers)
        self.used, self.lock = Counter(), threading.Lock()

    def complete(self, ids: list[int], max_tokens: int, sampling: dict, stops: tuple, seed: str, role: str) -> tuple[list[int], int | None, str]:
        body = {"model": self.name, "prompt": ids, "max_tokens": max_tokens, **sampling, "stop_token_ids": list(stops), "skip_special_tokens": False,
                "return_token_ids": True, "seed": int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)}
        for attempt in range(4):
            try:
                r = self.client.post(f"{self.base}/v1/completions", json=body, timeout=900)
                r.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
        data = r.json()
        ch, out = data["choices"][0], list(data["choices"][0].get("token_ids") or [])
        stop = ch.get("stop_reason")
        stop_id = stop if isinstance(stop, int) else (out[-1] if out and out[-1] in stops else None)
        with self.lock:
            self.used[f"{role}_prompt"] += len(ids)
            self.used[f"{role}_new"] += len(out)
            self.used[f"{role}_calls"] += 1
        return out, stop_id, "length" if ch.get("finish_reason") == "length" else "stop"

    def turn(self, ids: list[int], max_new: int, seed: str) -> tuple[list[int], int | None, str]:
        out, stop_id, finish = self.complete(ids, max_new, self.sampling, template.STOP_IDS, seed, "searcher")
        if stop_id == template.TOOL_CALL_END and (not out or out[-1] != stop_id):
            out.append(stop_id)  # the call's closing tag must be in the text the parser reads
        return out, stop_id, finish

    def one(self, talk: list[dict], thinking: bool, max_tokens: int, role: str, seed: str) -> str:
        """The text of one reply, after any thinking. A thought that does not end in time is ended for the model."""
        tok, stops = template.tokenizer(), (template.IM_END, template.ENDOFTEXT)
        ids = template.encode(tok.apply_chat_template(talk, tokenize=False, add_generation_prompt=True, enable_thinking=thinking))
        sampling = self.sampling if thinking else reading.STEADY
        out, _, _ = self.complete(ids, max_tokens, sampling, stops, seed, role)
        text = tok.decode(out, skip_special_tokens=True)
        if not thinking:
            return text
        if template.THINK_END in out:
            return tok.decode(out[out.index(template.THINK_END) + 1:], skip_special_tokens=True)
        more, _, _ = self.complete(ids + out + template.encode(LAST[role]), 512, sampling, stops, seed + ":last", role)
        return LAST[role].rsplit("\n", 1)[-1] + tok.decode(more, skip_special_tokens=True)

    def replies(self, talks: list[list[dict]], *, thinking: bool, max_tokens: int, role: str, seed: str) -> list[str]:
        jobs = [self.pool.submit(self.one, t, thinking, max_tokens, role, f"{seed}:{i}") for i, t in enumerate(talks)]
        out = []
        for j in jobs:
            try:
                out.append(j.result())
            except httpx.HTTPError:  # the harness treats a page without a note as unread
                out.append("")
        return out


class Pair:
    """Two served models: one searches, the other plans, reads and writes."""

    def __init__(self, searcher: Server, rest: Server):
        self.turn, self.replies, self.servers = searcher.turn, rest.replies, (searcher, rest)

    @property
    def used(self) -> Counter:
        return self.servers[0].used + self.servers[1].used


def first_notes(run: str) -> dict[str, dict[str, dict]]:
    """Question -> page -> note, from another run's first search. A page it read twice had been turned down there."""
    out: dict[str, dict[str, dict]] = {}
    for r in (json.loads(x) for x in (Path(run) / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()):
        first = {d for d, _ in (r["calls_log"][0].get("read") or [])} if r["calls_log"] else set()
        out[r["query_id"]] = {n["docid"]: {"title": n["title"], "match": "none", "facts": "", "answer": ""} if n["reads"] > 1 else
                              {k: n[k] for k in ("title", "match", "facts", "answer")} for n in r["notes"] if n["docid"] in first}
    return out


def changed(settings: reading.Settings, pairs: list[str]) -> reading.Settings:
    """`name=value` pairs applied to the settings, with each value in the type of its default. `t=0.6` style sampling
    changes are written sampling.temperature=0.6."""
    values = dataclasses.asdict(settings)
    for pair in pairs:
        name, text = pair.split("=", 1)
        if name.startswith("sampling."):
            values["sampling"][name.split(".", 1)[1]] = float(text)
            continue
        kind = type(values[name])
        values[name] = text.lower() in ("1", "true", "yes") if kind is bool else kind(text)
    return reading.Settings(**values)


def marks(res: dict, gold: set[str], evidence: set[str]) -> dict:
    """What the records can say about the benchmark's own pages: found, read, noted, opened."""
    found = {d for e in res["calls_log"] for d in e.get("hits") or []}
    read = {d for e in res["calls_log"] for d, _ in e.get("read") or []}
    noted = {n["docid"] for n in res["notes"] if n["match"] != "none"}
    opened = {e["opened"] for e in res["calls_log"] if e.get("opened")}
    both = gold | evidence
    return {"gold_found": bool(found & gold), "gold_read": bool(read & gold), "gold_noted": bool(noted & gold), "gold_opened": bool(opened & gold),
            "evidence_found": bool(found & both), "evidence_read": bool(read & both), "evidence_noted": bool(noted & both)}


def questions(a: argparse.Namespace) -> list[dict]:
    items = [json.loads(x) for x in ITEMS.read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.ids:
        keep = list(dict.fromkeys(json.loads(x)["query_id"] for x in Path(a.ids).read_text(encoding="utf-8").splitlines() if x.strip()))
        if a.finished:  # only what the run that wrote this list has finished, still in the list's order
            there = Path(a.ids).parent / "results.jsonl"
            finished = {json.loads(x)["query_id"] for x in there.read_text(encoding="utf-8").splitlines() if x.strip()} if there.exists() else set()
            keep = [q for q in keep if q in finished]
        by_id = {x["query_id"]: x for x in items}
        items = [by_id[q] for q in keep]
    else:
        items = [x for x in items if x["split"] == a.split]
    return items[a.skip:][: a.limit or None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--finished", action="store_true", help="with --ids RUN/launched.jsonl: only the questions RUN finished, in launch order")
    ap.add_argument("--split", default="dev", choices=("smoke", "dev", "test"))
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-in-flight", type=int, default=12)
    ap.add_argument("--launch-min", type=float, default=0.0, help="no launch after this many minutes; 0 launches every question")
    ap.add_argument("--draw", type=int, default=0, help="another draw gives every request another seed")
    ap.add_argument("--set", action="append", default=[], help="a setting of the harness, as name=value")
    ap.add_argument("--choice", action="append", default=[], help="a file with settings that a test on the VM chose")
    ap.add_argument("--reader-model", default="", help="another served model that plans, reads and writes; --model then only searches")
    ap.add_argument("--reader-port", type=int, default=8000)
    ap.add_argument("--notes-from", default="", help="a run whose notes on the first search are used again")
    ap.add_argument("--corpus", default=config.VM_CORPUS_GLOB)
    ap.add_argument("--index", default=config.VM_INDEX_GLOB)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    settings = reading.Settings()
    for path in a.choice:
        chosen = json.loads(Path(path).read_text(encoding="utf-8"))
        settings = dataclasses.replace(settings, **{k: chosen[k] for k in ("reader_prompt", "sweep", "ask_whole") if k in chosen})
    settings = changed(settings, a.set)
    (out / "settings.json").write_text(reading.settings_record(settings), encoding="utf-8")
    results = out / "results.jsonl"
    done = {json.loads(x)["query_id"] for x in results.read_text(encoding="utf-8").splitlines() if x.strip()} if results.exists() else set()
    todo = [x for x in questions(a) if x["query_id"] not in done]

    from qrkit.browser.dense import DenseSearcher  # needs torch and the GPU

    t0 = time.time()
    corpus = Corpus([Path(p) for p in sorted(glob.glob(os.path.expanduser(a.corpus)))])
    searcher, ranker = DenseSearcher(os.path.expanduser(a.index)), passages.Ranker.load()
    print(f"  {len(corpus)} pages, {len(todo)} questions, ready in {time.time() - t0:.0f} s; {reading.settings_record(settings)}", flush=True)
    server = Server(f"http://127.0.0.1:{a.port}", a.model, settings.sampling)
    if a.reader_model:
        server = Pair(server, Server(f"http://127.0.0.1:{a.reader_port}", a.reader_model, settings.sampling))
    known = first_notes(a.notes_from) if a.notes_from else {}
    template.tokenizer()  # loaded once, before the threads ask for it
    lock, start = threading.Lock(), time.time()

    def run_one(item: dict) -> None:
        qid = item["query_id"]
        with lock, (out / "launched.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"query_id": qid, "t": round(time.time() - start, 1)}) + "\n")
        try:
            res = reading.run_question(item["question"], server, corpus, searcher, ranker, settings, seed=f"{qid}:{a.draw}", known=known.get(qid))
        except Exception as exc:  # noqa: BLE001  one failed question must not stop the run
            res = {"answer": "", "by": "", "end": f"crash: {type(exc).__name__}: {str(exc)[:200]}", "turns": [], "calls": {}, "calls_log": [],
                   "notes": [], "pages_read": 0, "generated_tokens": 0, "prompt_tokens": 0, "seconds": 0.0, "ids": []}
        np.save(out / "tokens" / f"{qid}.npy", np.asarray(res.pop("ids"), dtype=np.int32))
        res.update(query_id=qid, model=a.model, reader=a.reader_model or a.model, draw=a.draw, **marks(res, set(item["gold"]), set(item["evidence"])))
        with lock, results.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    with cf.ThreadPoolExecutor(max_workers=a.max_in_flight) as pool:
        running: set[cf.Future] = set()
        for item in todo:
            while len(running) >= a.max_in_flight:
                _, running = cf.wait(running, timeout=2, return_when=cf.FIRST_COMPLETED)
            if a.launch_min and time.time() - start > a.launch_min * 60:
                break
            running.add(pool.submit(run_one, item))
        cf.wait(running)

    rows = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines() if x.strip()]
    mean = lambda key: round(sum(r[key] for r in rows) / max(1, len(rows)), 1)  # noqa: E731
    summary = {"model": a.model, "questions": len(rows), "minutes": round((time.time() - start) / 60, 1), "ends": dict(Counter(r["end"].split(":")[0] for r in rows)),
               "answered_by": dict(Counter(r["by"] for r in rows)), "mean_searcher_tokens": mean("generated_tokens"), "mean_pages_read": mean("pages_read"),
               "mean_context": mean("prompt_tokens"), **{k: sum(r[k] for r in rows) for k in marks({"calls_log": [], "notes": []}, set(), set())},
               "server_tokens": dict(server.used)}
    (out / f"summary_{int(start)}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("  " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
