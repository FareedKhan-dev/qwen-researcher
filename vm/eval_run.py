"""vm/eval_run.py: run BrowseComp-Plus questions through the agent loop against a local vLLM server (VM).

    python vm/eval_run.py --model base --split test --out runs/eval/base_test --launch-min 80
    python vm/eval_run.py --model trained --split test --out runs/eval/trained_test --same-as runs/eval/base_test

Questions launch in the sealed order of their split, at most `--max-in-flight` at a time, and a launch also
waits while live contexts fill `--kv-fraction` of the server's KV pool. Running questions are kept inside
`--resident-fraction` of the pool: when their contexts outgrow it, the youngest wait between turns
(`Residency`, amendment 2). With `--launch-min` (amendment 1)
questions launch for that many minutes and every launched question then runs to its own limits, so no
outcome depends on a deadline; N is the number launched. `--same-as` runs exactly another run's launched
questions, with no window. (`--box-min` without `--launch-min` keeps the original box: launches stop
`--stop-launch-min` before it closes and a question still running when it closes is stopped.) Every launch
is written to `<out>/launched.jsonl` as it happens and the window's start to `<out>/window.json`, so N
survives a crash and a rerun finishes the launched questions first. Every request carries a seed made from
the question and turn. Results append to `<out>/results.jsonl` as each question ends, token ids go to
`<out>/tokens/<qid>.npy`, and a rerun skips finished questions. The records hold model answers and search queries, which quote BC+ questions: they
stay in runs/ (git-ignored) and are never printed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrkit import agent, config, convert, template  # noqa: E402
from qrkit.browser.backend import Corpus, CorpusBackend  # noqa: E402
from qrkit.browser.render import Browser  # noqa: E402

ITEMS = config.RUNS / "bcplus" / "eval_items.jsonl"


class Recorder:
    """A browser for one episode that also notes what each call surfaced: search hits and opened pages."""

    def __init__(self, corpus: Corpus, searcher, targets: set[str]):
        self.backend = CorpusBackend(corpus, searcher)
        self.browser = Browser(self.backend)
        self.corpus, self.targets = corpus, targets
        self.log: list[dict] = []

    def call(self, name: str, args: dict) -> str:
        out = self.browser.call(name, args)
        entry = {"name": name}
        if name == "browser.search":
            hits = list(self.backend.last_hits)
            entry["hits"] = hits
            entry["target_hits"] = [d for d in hits if d in self.targets]
        elif name == "browser.open" and self.browser.last_open_url:
            docid = self.corpus.id_of_url.get(self.browser.last_open_url)
            entry["opened"] = docid
            entry["target"] = docid in self.targets if docid else False
        self.log.append(entry)
        return out


def metrics(client: httpx.Client, base: str) -> dict:
    """The server's counters we track: prefix-cache queries and hits, preemptions, prompt and generated tokens."""
    try:
        text = client.get(f"{base}/metrics", timeout=30).text
    except httpx.HTTPError:
        return {}
    out = {}
    for name in ("prefix_cache_queries", "prefix_cache_hits", "num_preemptions", "prompt_tokens",
                 "generation_tokens"):
        vals = [float(m.group(1)) for m in re.finditer(rf"^vllm:{name}(?:_total)?(?:{{[^}}]*}})? ([0-9.eE+-]+)$", text, re.M)]
        if vals:
            out[name] = sum(vals)
    return out


def kv_tokens(server_log: str, fallback: int) -> int:
    """The server's KV pool in tokens, from vLLM's own startup line, or the fallback when it is not there."""
    try:
        text = Path(server_log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return fallback
    hits = re.findall(r"KV cache size: ([\d,]+) tokens", text)
    return int(hits[-1].replace(",", "")) if hits else fallback


class Residency:
    """Load control for the KV pool: which unfinished questions may hold their context in it.

    Contexts only grow, so questions that fitted when they launched can outgrow the pool together. Left alone,
    the server then drops one conversation to read another back in, on every turn, and generates almost
    nothing (the first base run, D22). Here questions keep their launch order: each may send its next turn
    only if its context fits beside those of the older ones that fit. The youngest wait between turns and are
    read back in once, when an older one ends. The oldest always fits, so something always runs. Waiting
    decides when a turn runs, never what the model is asked.
    """

    def __init__(self, capacity: int, headroom: int = 6000):
        self.capacity, self.headroom = capacity, headroom  # headroom: one turn's new tokens and its result
        self.need: dict[str, int] = {}  # unfinished questions in launch order -> tokens they need
        self.cond = threading.Condition()
        self.waits = 0

    def residents(self) -> set[str]:
        total, inside = 0, set()
        for qid, tokens in self.need.items():
            if not inside or total + tokens <= self.capacity:
                total += tokens
                inside.add(qid)
        return inside

    def enter(self, qid: str, tokens: int) -> None:
        with self.cond:
            self.need[qid] = tokens + self.headroom

    def wait_turn(self, qid: str, tokens: int) -> float:
        """Block until this question may run a turn on `tokens` of context; returns the seconds it waited."""
        t0 = time.time()
        with self.cond:
            self.need[qid] = tokens + self.headroom
            if qid not in self.residents():
                self.waits += 1
                while qid not in self.residents():
                    self.cond.wait(timeout=5)
        return time.time() - t0

    def leave(self, qid: str) -> None:
        with self.cond:
            self.need.pop(qid, None)
            self.cond.notify_all()


def make_generate(client: httpx.Client, base: str, model: str, qid: str, box_end: float, usage: dict,
                  live: dict | None = None, residency: Residency | None = None, waited: dict | None = None):
    turn = {"n": 0}

    def generate(prompt_ids: list[int], max_new: int) -> tuple[list[int], int | None, str]:
        if time.time() > box_end:
            raise agent.StopEpisode("box closed")
        if live is not None:
            live[qid] = len(prompt_ids)  # what this episode holds in the KV pool now
        if residency is not None:
            seconds = residency.wait_turn(qid, len(prompt_ids))
            if waited is not None:
                waited["s"] += seconds
        turn["n"] += 1
        seed = int(hashlib.sha256(f"{qid}:{turn['n']}".encode()).hexdigest()[:8], 16)
        body = {"model": model, "prompt": prompt_ids, "max_tokens": max_new, **config.SAMPLING,
                "stop_token_ids": list(template.STOP_IDS), "skip_special_tokens": False,
                "return_token_ids": True, "seed": seed}
        for attempt in range(4):
            try:
                r = client.post(f"{base}/v1/completions", json=body, timeout=1800)
                r.raise_for_status()
                break
            except httpx.HTTPError as exc:
                if attempt == 3 or time.time() > box_end:
                    raise agent.StopEpisode(f"server error: {type(exc).__name__}") from exc
                time.sleep(5 * (attempt + 1))
        data = r.json()
        ch = data["choices"][0]
        ids = list(ch.get("token_ids") or [])
        stop = ch.get("stop_reason")
        stop_id = stop if isinstance(stop, int) else (ids[-1] if ids and ids[-1] in template.STOP_IDS else None)
        if stop_id == template.TOOL_CALL_END and (not ids or ids[-1] != stop_id):
            ids.append(stop_id)  # the call's closing tag must be in the text the parser reads
        details = (data.get("usage") or {}).get("prompt_tokens_details") or {}
        with usage["lock"]:
            usage["prompt"] += (data.get("usage") or {}).get("prompt_tokens", 0)
            usage["cached"] += details.get("cached_tokens") or 0
        return ids, stop_id, "length" if ch.get("finish_reason") == "length" else "stop"

    return generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, choices=("smoke", "dev", "test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--launch-min", type=float, default=0.0, help="launch window in minutes; 0 keeps the box rule")
    ap.add_argument("--box-min", type=float, default=config.EVAL_BOX_S / 60)
    ap.add_argument("--stop-launch-min", type=float, default=config.LAUNCH_STOP_BEFORE_S / 60)
    ap.add_argument("--max-in-flight", type=int, default=config.MAX_IN_FLIGHT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--corpus", default=config.VM_CORPUS_GLOB)
    ap.add_argument("--index", default=config.VM_INDEX_GLOB)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--kv-tokens", type=int, default=450_000)
    ap.add_argument("--kv-fraction", type=float, default=config.KV_LAUNCH_FRACTION)
    ap.add_argument("--resident-fraction", type=float, default=config.KV_RESIDENT_FRACTION)
    ap.add_argument("--same-as", default="", help="run exactly the questions in this run's results, in order")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    items = [json.loads(x) for x in ITEMS.read_text(encoding="utf-8").splitlines() if x.strip()]
    items = [x for x in items if x["split"] == a.split][: a.limit or None]
    if a.same_as:  # the trained model runs exactly the questions the base model launched, in the same order
        src = Path(a.same_as) / "launched.jsonl"
        src = src if src.exists() else Path(a.same_as) / "results.jsonl"
        keep = list(dict.fromkeys(json.loads(x)["query_id"] for x in src.read_text(encoding="utf-8").splitlines() if x.strip()))
        by_id = {x["query_id"]: x for x in items}
        items = [by_id[q] for q in sorted(keep, key=[x["query_id"] for x in items].index)]
    results = out / "results.jsonl"
    done = set()
    if results.exists():
        done = {json.loads(x)["query_id"] for x in results.read_text(encoding="utf-8").splitlines() if x.strip()}

    from qrkit.browser.dense import DenseSearcher  # needs torch and the GPU

    t0 = time.time()
    corpus = Corpus([Path(p) for p in sorted(glob.glob(os.path.expanduser(a.corpus)))])
    searcher = DenseSearcher(os.path.expanduser(a.index))
    print(f"  corpus {len(corpus)} documents, index {searcher.matrix.shape}, {time.time() - t0:.0f} s", flush=True)

    base = f"http://127.0.0.1:{a.port}"
    client = httpx.Client(limits=httpx.Limits(max_connections=a.max_in_flight + 4))
    usage = {"prompt": 0, "cached": 0, "lock": threading.Lock()}
    write_lock = threading.Lock()
    start = time.time()
    launch_log = out / "launched.jsonl"
    before_launch = [json.loads(x)["query_id"] for x in launch_log.read_text(encoding="utf-8").splitlines()
                     if x.strip()] if launch_log.exists() else []
    if a.same_as:
        box_end = launch_end = float("inf")  # every question of the other run, each to its own limits
    elif a.launch_min > 0:
        window = out / "window.json"
        if window.exists():  # a rerun keeps the original window, so N is never reset
            opened = json.loads(window.read_text(encoding="utf-8"))["start"]
        else:
            opened = start
            window.write_text(json.dumps({"start": opened, "launch_min": a.launch_min}), encoding="utf-8")
        box_end, launch_end = float("inf"), opened + a.launch_min * 60
    else:
        box_end = start + a.box_min * 60
        launch_end = box_end - a.stop_launch_min * 60
    redo = [q for q in before_launch if q not in done]  # launched before a crash, not finished: finish them first
    if redo:
        by_id = {x["query_id"]: x for x in items}
        items = [by_id[q] for q in redo if q in by_id] + [x for x in items if x["query_id"] not in before_launch]
    redo_set = set(redo)
    before = metrics(client, base)
    launched: list[str] = []
    pool_tokens = kv_tokens(a.server_log, a.kv_tokens) if a.server_log else a.kv_tokens
    live: dict[str, int] = {}
    residency = Residency(int(a.resident_fraction * pool_tokens))
    print(f"  KV pool {pool_tokens:,} tokens; a new question launches only below {a.kv_fraction:.0%} of it, and "
          f"running questions may hold {a.resident_fraction:.0%}", flush=True)

    def run_one(item: dict) -> None:
        qid = item["query_id"]
        rec = Recorder(corpus, searcher, set(item["gold"]) | set(item["evidence"]))
        msgs = [{"role": "system", "content": convert.system_prompt()},
                {"role": "user", "content": f"Question: {item['question']}"}]
        t, waited = time.time(), {"s": 0.0}
        try:
            res = agent.run_episode(msgs, make_generate(client, base, a.model, qid, box_end, usage, live, residency, waited),
                                    rec, page_url=lambda: rec.browser.last_open_url,
                                    clock=lambda: time.time() - waited["s"])
        except Exception as exc:  # noqa: BLE001  one failed episode must not stop the box
            res = {"answer": "", "end": f"crash: {type(exc).__name__}: {str(exc)[:200]}", "turns": [], "calls": {},
                   "generated_tokens": 0, "prompt_tokens": 0, "seconds": round(time.time() - t, 2), "ids": []}
        finally:
            live.pop(qid, None)
            residency.leave(qid)
        ids = res.pop("ids")
        np.save(out / "tokens" / f"{qid}.npy", np.asarray(ids, dtype=np.int32))
        opened = [e["opened"] for e in rec.log if e.get("opened")]
        res.update(query_id=qid, model=a.model, split=a.split, launched_at=round(t - start, 1),
                   waited_s=round(waited["s"], 1), calls_log=rec.log,
                   opened=opened, target_opened=any(e.get("target") for e in rec.log),
                   target_searched=any(e.get("target_hits") for e in rec.log))
        with write_lock, results.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    with cf.ThreadPoolExecutor(max_workers=a.max_in_flight) as pool:
        running: set[cf.Future] = set()
        for item in items:
            if item["query_id"] in done:
                continue
            again = item["query_id"] in redo_set
            # launch when a slot is free and the live contexts leave room in the KV pool
            while len(running) >= a.max_in_flight or (
                    running and sum(live.values()) + 6000 > a.kv_fraction * pool_tokens):
                finished, running = cf.wait(running, timeout=2, return_when=cf.FIRST_COMPLETED)
                if time.time() > launch_end and not again:
                    break
            if time.time() > launch_end and not again:
                break
            launched.append(item["query_id"])
            if not again:
                with launch_log.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"query_id": item["query_id"], "t": round(time.time() - start, 1)}) + "\n")
            live[item["query_id"]] = 4000  # held until its first request reports the real length
            residency.enter(item["query_id"], 4000)
            running.add(pool.submit(run_one, item))
        cf.wait(running)

    after = metrics(client, base)
    rows = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines() if x.strip()]
    ends: dict[str, int] = {}
    for r in rows:
        key = r["end"].split(":")[0]
        ends[key] = ends.get(key, 0) + 1
    gen = sum(r["generated_tokens"] for r in rows)
    n_launched = sum(1 for x in launch_log.read_text(encoding="utf-8").splitlines() if x.strip()) if launch_log.exists() else len(launched)
    summary = {"model": a.model, "split": a.split, "launched_this_run": len(launched), "launched_total": n_launched,
               "finished": len(rows), "launch_window_min": a.launch_min or None, "same_as": a.same_as or None,
               "minutes": round((time.time() - start) / 60, 1), "ends": ends,
               "generated_tokens": gen, "mean_generated": round(gen / max(1, len(rows))),
               "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
               "target_opened": sum(r["target_opened"] for r in rows),
               "client_cached_share": round(usage["cached"] / max(1, usage["prompt"]), 4),
               "waits_for_memory": residency.waits,
               "mean_waited_s": round(sum(r.get("waited_s", 0.0) for r in rows) / max(1, len(rows)), 1),
               "server_before": before, "server_after": after}
    (out / f"summary_{int(start)}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("  " + json.dumps({k: v for k, v in summary.items() if not k.startswith("server")}), flush=True)


if __name__ == "__main__":
    main()
