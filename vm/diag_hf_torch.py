"""vm/diag_hf_torch.py: transformers with fla blocked against transformers with fla, and against a vLLM server.

    python vm/diag_hf_torch.py [--served NAME]

Blocks `import fla` before transformers is imported, so the Gated DeltaNet layers run transformers' own
PyTorch path. Compares those log-probabilities on the two parity prompts with the fla-backed reference
(runs/checks/base_hf_logprobs.json) and, when a server name is given, with vLLM's prompt log-probabilities.
"""

import argparse
import json
import sys
from pathlib import Path

sys.modules["fla"] = None  # any `import fla...` now raises ImportError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vm"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import export  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--served", default="")
a = ap.parse_args()

model = AutoModelForCausalLM.from_pretrained(ROOT / "runs" / "models" / "base", torch_dtype=torch.bfloat16).to("cuda").eval()
torch_lp = [export.token_logprobs(model, p) for p in export.prompts()]
ref = [torch.tensor(x) for x in json.loads((ROOT / "runs" / "checks" / "base_hf_logprobs.json").read_text())["logprobs"]]
export.compare(ref, torch_lp, "diag_hf_fla_vs_hf_torch", 2e-2, 0.6)

if a.served:
    import urllib.request
    got = []
    for ids in export.prompts():
        body = json.dumps({"model": a.served, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                           "prompt_logprobs": 0}).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            pl = json.loads(r.read())["choices"][0]["prompt_logprobs"]
        row = []
        for t in range(1, len(ids)):  # the prompt token's own entry, as checks.py parity reads it
            entry = pl[t] or {}
            hit = entry.get(str(ids[t])) or entry.get(ids[t])
            row.append(hit["logprob"] if hit else float("nan"))
        got.append(torch.tensor(row))
    out = ROOT / "runs" / "checks"
    (out / f"diag_vllm_{a.served}_logprobs.json").write_text(json.dumps([g.tolist() for g in got]))
    (out / "diag_hf_torch_bf16_logprobs.json").write_text(json.dumps([g.tolist() for g in torch_lp]))
    export.compare(ref, got, f"diag_hf_fla_vs_{a.served}", 2e-2, 0.6)
    export.compare(torch_lp, got, f"diag_hf_torch_vs_{a.served}", 2e-2, 0.6)
    d = (ref[0] - got[0]).abs()
    for lo, hi in ((0, 16), (16, 128), (128, 512), (512, 1023)):
        print(f"  prompt 0, positions {lo}-{hi}: mean |hf_fla - vllm| {d[lo:hi].mean():.4f}")
