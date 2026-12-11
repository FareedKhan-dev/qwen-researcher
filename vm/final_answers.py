"""vm/final_answers.py: one last turn for every question that ended without an answer (amendment 7).

    python vm/final_answers.py --run runs/eval/trained_test --model trained --out runs/eval/trained_forced

The sealed test counts a question without a final message as wrong. Here the same model is asked what it would
have answered. The conversation is taken token for token from the run's record, where it stops just before a turn
of the model. That turn is begun for it: one sentence saying that no calls are left, the end of the thinking, and
the first word of the answer format. The model writes the rest, with the sealed sampling. A conversation that
leaves no room for an answer loses whole turns from its end until it does. Questions that were answered in the
test are left alone. The output holds model answers about benchmark questions: it stays in runs/ (git-ignored).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qrkit import config, template  # noqa: E402

LAST_WORDS = "I have no calls left, so I answer now with what I have read.\n</think>\n\nExplanation:"
ROOM = 2048  # tokens for the answer


def turn_starts(ids: np.ndarray, head: list[int]) -> list[int]:
    """Where each turn of the model begins: the position right after its opening tokens."""
    return [int(i) + len(head) for i in np.flatnonzero(ids == head[0]) if ids[i:i + len(head)].tolist() == head]


def last_turn(ids: np.ndarray, head: list[int], ending: list[int], limit: int) -> tuple[list[int], int]:
    """The prompt for the last turn, and how many turns had to go to make room for it."""
    starts = turn_starts(ids, head)
    assert starts and starts[-1] == len(ids), "the record must stop where the model was about to write"
    fits = [s for s in starts if s + len(ending) + ROOM <= limit]
    return ids[:fits[-1]].tolist() + ending, len(starts) - len(fits)


def main() -> None:
    import httpx

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    path = out / "results.jsonl"
    done = {json.loads(x)["query_id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()} if path.exists() else set()
    todo = [r["query_id"] for r in rows if r["end"] != "answered" and r["query_id"] not in done]
    head, ending = template.encode("<|im_start|>assistant\n<think>\n"), template.encode(LAST_WORDS)
    client, lock, t0 = httpx.Client(), threading.Lock(), time.time()

    def one(qid: str) -> None:
        prompt, gone = last_turn(np.load(run / "tokens" / f"{qid}.npy"), head, ending, config.MAX_CONTEXT)
        body = {"model": a.model, "prompt": prompt, "max_tokens": ROOM, **config.SAMPLING, "stop_token_ids": list(template.STOP_IDS),
                "skip_special_tokens": True, "seed": int(hashlib.sha256(f"{qid}:final".encode()).hexdigest()[:8], 16)}
        for attempt in range(4):
            try:
                r = client.post(f"http://127.0.0.1:{a.port}/v1/completions", json=body, timeout=900)
                r.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                time.sleep(10)
        ch, usage = r.json()["choices"][0], r.json()["usage"]
        row = {"query_id": qid, "model": a.model, "answer": "Explanation:" + ch["text"], "turns_removed": gone,
               "prompt_tokens": usage["prompt_tokens"], "generated_tokens": usage["completion_tokens"], "finish": ch["finish_reason"]}
        with lock, path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(one, q) for q in todo]):
            if f.exception():
                print(f"  one question failed: {type(f.exception()).__name__}", flush=True)
    n = sum(1 for x in path.read_text(encoding="utf-8").splitlines() if x.strip()) if path.exists() else 0
    print(f"  {a.model}: {n} of {len(todo) + len(done)} last answers in {time.time() - t0:.0f} s", flush=True)  # the steps after this one go on either way


if __name__ == "__main__":
    main()
