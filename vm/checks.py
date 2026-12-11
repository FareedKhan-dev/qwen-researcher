"""vm/checks.py: the smoke-phase gates on the VM, each writing runs/checks/<name>.json.

    python vm/checks.py reference --model-dir runs/models/base --name base     (training venv, GPU free)
    python vm/checks.py parity --name base --served base [--port 8000]          (serving venv, server up)
    python vm/checks.py retrieval --corpus DIR --index GLOB [--n 50]            (serving venv, GPU)
    python vm/checks.py replay --served base [--port 8000] [--n 16]             (serving venv, server up)

reference/parity: vLLM's prompt log-probabilities against transformers' in fp32, relative to
transformers' own bf16 drift (D20).
retrieval: our dense search must return their logged result lists for the same queries.
replay: 16 of OpenResearcher-30B's logged BC+ trajectories are replayed turn by turn, as append-only token
prompts; past 40K tokens of context at least 80% of prompt tokens must come from the prefix cache, with no
preemption. Queries and trajectories quote BC+ questions; only rates are printed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vm"))

CHECKS = ROOT / "runs" / "checks"


def write(name: str, result: dict) -> dict:
    CHECKS.mkdir(parents=True, exist_ok=True)
    (CHECKS / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("  " + json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}), flush=True)
    return result


def reference(model_dir: str, name: str) -> None:
    """transformers' log-probabilities of MODEL_DIR on the two parity prompts, in bf16 (as served) and in
    fp32 (the high-precision reference the parity rule measures against, D20)."""
    import torch
    from transformers import AutoModelForCausalLM

    import export
    for tag, dtype in (("hf", torch.bfloat16), ("hf32", torch.float32)):
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to("cuda").eval()
        lps = [export.token_logprobs(model, p).tolist() for p in export.prompts()]
        write(f"{name}_{tag}_logprobs", {"name": name, "dtype": str(dtype), "logprobs": lps})
        del model
        torch.cuda.empty_cache()


def parity(name: str, served: str, port: int) -> None:
    """vLLM against transformers in fp32 (D20). Gated DeltaNet in bf16 drifts about 0.1 per token from fp32 in
    every implementation (measured on the base export: vLLM 0.081, transformers with fla 0.095, without 0.106),
    so the rule is relative: vLLM may sit no farther from fp32 than 1.25 times transformers' own bf16 path, its
    largest gap no more than 1.5 times, and its mean log-probability within 0.02 of fp32's. A broken export or
    loader adds error on top of that floor."""
    import httpx
    import torch

    import export
    ref32 = [torch.tensor(x) for x in json.loads((CHECKS / f"{name}_hf32_logprobs.json").read_text(encoding="utf-8"))["logprobs"]]
    hf16 = [torch.tensor(x) for x in json.loads((CHECKS / f"{name}_hf_logprobs.json").read_text(encoding="utf-8"))["logprobs"]]
    got = []
    for ids in export.prompts():
        r = httpx.post(f"http://127.0.0.1:{port}/v1/completions", timeout=600,
                       json={"model": served, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0})
        r.raise_for_status()
        pl = r.json()["choices"][0]["prompt_logprobs"]
        row = []
        for t in range(1, len(ids)):
            entry = pl[t] or {}
            hit = entry.get(str(ids[t])) or entry.get(ids[t])
            row.append(hit["logprob"] if hit else float("nan"))
        got.append(torch.tensor(row))
    hf = export.compare(ref32, hf16, f"hf_bf16_{name}_vs_fp32", tol_mean=1.0, tol_max=99.0)
    vl = export.compare(ref32, got, f"vllm_{name}_vs_fp32", tol_mean=1.25 * hf["mean_abs"], tol_max=1.5 * hf["max_abs"])
    bias = float(torch.cat(got).mean() - torch.cat(ref32).mean())
    res = {"name": name, "hf_bf16_mean_abs": hf["mean_abs"], "vllm_mean_abs": vl["mean_abs"],
           "hf_bf16_max_abs": hf["max_abs"], "vllm_max_abs": vl["max_abs"], "mean_logprob_bias": round(bias, 5)}
    res["ok"] = bool(vl["ok"] and abs(bias) <= 0.02)
    write(f"parity_{name}", res)
    if not res["ok"]:
        sys.exit(f"vLLM disagrees with transformers on {name} beyond the bf16 noise floor")


def retrieval(corpus: str, index: str, n: int) -> None:
    from qrkit.browser.dense import DenseSearcher
    cases = [json.loads(x) for x in (ROOT / "runs" / "data" / "snippet_cases.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    random.Random(0).shuffle(cases)
    cases = cases[:n]
    s = DenseSearcher(index)
    exact = overlap = same10 = n10 = 0
    for c in cases:
        theirs = c["docids"]
        k = len(theirs)
        ours = [d for d, _ in s.search(c["query"], 20)][:k]
        exact += ours == theirs
        overlap += len(set(ours) & set(theirs)) / max(1, k)
        if k >= 10:
            n10 += 1
            same10 += set(ours[:10]) == set(theirs[:10])
    res = {"queries": len(cases), "same_list_in_order": exact, "mean_overlap": round(overlap / max(1, len(cases)), 4),
           "same_top10_set": same10, "with_10_or_more": n10}
    res["ok"] = res["mean_overlap"] >= 0.95
    write("retrieval", res)
    if not res["ok"]:
        sys.exit("dense search does not reproduce their logged results")


def _their_trajectories(n: int, lo: int, hi: int) -> list[list[int]]:
    """n logged OpenResearcher-30B trajectories rebuilt as our token sequences, between lo and hi tokens."""
    from qrkit import convert, template
    from qrkit.browser.validate import LOGS
    pool = []
    for shard in sorted(LOGS.glob("node_0_shard_*.jsonl")):
        for line in shard.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pool.append(line)
    random.Random(0).shuffle(pool)
    out = []
    for line in pool:
        d = json.loads(line)
        msgs = [{"role": "system", "content": convert.system_prompt()}, d["messages"][1]]
        for m in d["messages"][2:]:
            if m["role"] == "assistant":
                calls = [{"type": "function", "function": {"name": tc["function"]["name"],
                                                           "arguments": _args(tc["function"]["arguments"])}}
                         for tc in (m.get("tool_calls") or [])[:1]]
                msgs.append({"role": "assistant", "reasoning_content": m.get("reasoning_content") or "",
                             "content": m.get("content") or "", "tool_calls": calls})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "name": "browser", "content": m.get("content") or ""})
        if msgs[-1]["role"] == "tool":
            msgs = msgs[:-1]
        try:
            built = template.build_sequence(msgs)
        except Exception:  # noqa: BLE001  a malformed logged turn: skip the trajectory
            continue
        if lo <= len(built["ids"]) <= hi:
            out.append(_turn_prompts(msgs))
        if len(out) == n:
            break
    return out


def _args(a):
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a)
    except (TypeError, ValueError):
        return {"query": str(a)}


def _turn_prompts(msgs: list[dict]) -> list[list[int]]:
    """The append-only prompt before each assistant turn, built by the eval loop's own segment builder."""
    from qrkit import template
    p = template.TokenPrompt(msgs[:2])
    out = [list(p.ids)]
    tok = template.tokenizer()
    for m in msgs[2:]:
        if m["role"] == "assistant":
            ids = tok.encode(template.generation_text(m), add_special_tokens=False)
            stop = template.TOOL_CALL_END if m.get("tool_calls") else template.IM_END
            p.add_generation(ids, stop)
        else:
            p.add_result(m["content"])
            out.append(list(p.ids))
    return out


def replay(served: str, port: int, n: int) -> None:
    import httpx

    import eval_run
    trajs = _their_trajectories(n, 40_000, 120_000)
    client = httpx.Client(limits=httpx.Limits(max_connections=n + 4))
    base = f"http://127.0.0.1:{port}"
    before = eval_run.metrics(client, base)
    rows, lock = [], threading.Lock()

    def one(prompts: list[list[int]]) -> None:
        for ids in prompts:
            t = time.time()
            r = client.post(f"{base}/v1/completions", timeout=1800,
                            json={"model": served, "prompt": ids, "max_tokens": 1, "temperature": 0.0})
            r.raise_for_status()
            u = r.json().get("usage") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            with lock:
                rows.append({"prompt": u.get("prompt_tokens", len(ids)), "cached": cached, "s": round(time.time() - t, 3)})

    with cf.ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(one, trajs))
    after = eval_run.metrics(client, base)
    long_rows = [r for r in rows if r["prompt"] > 40_000]
    share = sum(r["cached"] for r in long_rows) / max(1, sum(r["prompt"] for r in long_rows))
    pre = after.get("num_preemptions", 0) - before.get("num_preemptions", 0)
    res = {"trajectories": len(trajs), "requests": len(rows), "requests_past_40k": len(long_rows),
           "cached_share_past_40k": round(share, 4), "preemptions": pre,
           "mean_seconds_past_40k": round(sum(r["s"] for r in long_rows) / max(1, len(long_rows)), 3),
           "rows": rows}
    res["ok"] = share >= 0.80 and pre == 0
    write("replay_gate", res)
    if not res["ok"]:
        sys.exit("the replay gate failed: prefix caching or memory is not holding at long contexts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=("reference", "parity", "retrieval", "replay"))
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--name", default="base")
    ap.add_argument("--served", default="base")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--corpus", default="")
    ap.add_argument("--index", default="")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    if a.check == "reference":
        reference(a.model_dir, a.name)
    elif a.check == "parity":
        parity(a.name, a.served, a.port)
    elif a.check == "retrieval":
        retrieval(a.corpus, a.index, a.n or 50)
    else:
        replay(a.served, a.port, a.n or 16)


if __name__ == "__main__":
    main()
