"""vm/diag_fp32.py MODE: log-probabilities of the base export in float32, as a high-precision reference.

    python vm/diag_fp32.py torch   fla blocked: transformers' PyTorch path in fp32 (the reference)
    python vm/diag_fp32.py fla     fla's kernels in fp32, then every saved bf16 result against the reference

Writes runs/checks/diag_fp32_<mode>_logprobs.json; the fla run prints each implementation's distance from
the fp32 PyTorch reference, so the bf16 noise floor of this hybrid model is measured, not assumed.
"""
import json
import sys
from pathlib import Path

if sys.argv[1] == "torch":
    sys.modules["fla"] = None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vm"))
import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import export  # noqa: E402

CH = ROOT / "runs" / "checks"
model = AutoModelForCausalLM.from_pretrained(ROOT / "runs" / "models" / "base", dtype=torch.float32).to("cuda").eval()
lp = [export.token_logprobs(model, p) for p in export.prompts()]
(CH / f"diag_fp32_{sys.argv[1]}_logprobs.json").write_text(json.dumps([x.tolist() for x in lp]))
if sys.argv[1] == "fla":
    ref = [torch.tensor(x) for x in json.loads((CH / "diag_fp32_torch_logprobs.json").read_text())]
    export.compare(ref, lp, "noise_fp32_fla_vs_fp32_torch", 2e-2, 0.6)
    for name, f in (("bf16_hf_fla", "base_hf_logprobs.json"), ("bf16_hf_torch", "diag_hf_torch_bf16_logprobs.json"),
                    ("bf16_vllm", "diag_vllm_base_vl_logprobs.json")):
        data = json.loads((CH / f).read_text())
        data = data["logprobs"] if isinstance(data, dict) else data
        export.compare(ref, [torch.tensor(x) for x in data], f"noise_{name}_vs_fp32_torch", 2e-2, 0.6)
    mean_ref = float(torch.cat(ref).mean())
    for name, f in (("bf16_vllm", "diag_vllm_base_vl_logprobs.json"), ("bf16_hf_fla", "base_hf_logprobs.json")):
        data = json.loads((CH / f).read_text())
        data = data["logprobs"] if isinstance(data, dict) else data
        print(f"  mean log-prob: fp32 {mean_ref:.4f}  {name} {float(torch.cat([torch.tensor(x) for x in data]).mean()):.4f}")
