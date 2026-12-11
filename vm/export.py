"""vm/export.py: one export path for both models, as text-only Qwen3_5ForCausalLM checkpoints (VM).

    python vm/export.py base  --source Qwen/Qwen3.5-4B --out runs/models/base
    python vm/export.py merge --base runs/models/base --adapter runs/train/<run>/final --out runs/models/<name>

`base` takes the language model and tied head out of the vision-language checkpoint (the vision tower and
the MTP layer are left behind) and checks the export's log-probabilities against the original model on two
training prompts. `merge` folds a LoRA adapter into the exported base and checks the merged model against
the unmerged adapter model. vLLM serves both outputs the same way, so base and trained differ only in
their weights. Each check writes runs/checks/<name>_parity.json and fails the command when the models
disagree beyond bf16 noise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
PROMPT_TOKENS = 1024


def prompts() -> list[list[int]]:
    """The first 1,024 tokens of two held-out training trajectories: real prompts in the eval's format."""
    import numpy as np
    z = np.load(ROOT / "runs" / "data" / "held_out.npz")
    offs = z["offsets"]
    return [z["ids"][offs[i]:offs[i] + PROMPT_TOKENS].tolist() for i in range(2)]


def token_logprobs(model, ids: list[int]):
    """log p(token t | tokens before t) for t >= 1, in float32."""
    import torch
    x = torch.as_tensor(ids, device="cuda")[None]
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1)
    return lp.gather(1, x[0, 1:, None])[:, 0].cpu()


def compare(a_list, b_list, name: str, tol_mean: float, tol_max: float) -> dict:
    import torch
    diffs = torch.cat([(a - b).abs() for a, b in zip(a_list, b_list)])
    out = {"name": name, "positions": int(diffs.numel()), "mean_abs": round(float(diffs.mean()), 5),
           "max_abs": round(float(diffs.max()), 5), "tol_mean": tol_mean, "tol_max": tol_max}
    out["ok"] = out["mean_abs"] <= tol_mean and out["max_abs"] <= tol_max
    path = ROOT / "runs" / "checks" / f"{name}_parity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("  " + json.dumps(out), flush=True)
    return out


def copy_tokenizer(out: Path) -> None:
    src = ROOT / "data" / "raw" / "qwen35_4b_tok"
    for f in TOKENIZER_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)


def export_base(source: str, out: Path) -> None:
    import torch
    from transformers import AutoConfig, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

    vl = Qwen3_5ForConditionalGeneration.from_pretrained(source, torch_dtype=torch.bfloat16).to("cuda").eval()
    text_cfg = AutoConfig.from_pretrained(source).text_config
    text_cfg.architectures = ["Qwen3_5ForCausalLM"]
    causal = Qwen3_5ForCausalLM(text_cfg).to(torch.bfloat16)
    causal.model.load_state_dict(vl.model.language_model.state_dict(), strict=True)  # raises on any mismatch
    causal.tie_weights()
    out.mkdir(parents=True, exist_ok=True)
    causal.save_pretrained(out, safe_serialization=True)
    copy_tokenizer(out)
    del causal
    # Check the checkpoint as it will be served and trained: reloaded from disk. The model built above had
    # every floating buffer cast to bf16 by .to(), including the non-persistent rotary inv_freq table that
    # from_pretrained keeps in fp32, which put its log-probabilities 0.108 off (D19); that buffer is never saved.
    saved = Qwen3_5ForCausalLM.from_pretrained(out, torch_dtype=torch.bfloat16).to("cuda").eval()
    assert torch.equal(saved.lm_head.weight, vl.lm_head.weight), "the tied head differs from the original"
    ref = [token_logprobs(vl, p) for p in prompts()]
    got = [token_logprobs(saved, p) for p in prompts()]
    check = compare(ref, got, "export_base", tol_mean=1e-3, tol_max=5e-2)
    if not check["ok"]:
        sys.exit("the exported text model disagrees with the original; not serving it")


def merge(base: Path, adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForCausalLM

    # in fp32, so the check tests the merge itself and not bf16 drift (D20); saved in bf16 like the base
    model = Qwen3_5ForCausalLM.from_pretrained(base, dtype=torch.float32).to("cuda").eval()
    before = [token_logprobs(model, p) for p in prompts()]
    peft = PeftModel.from_pretrained(model, adapter).eval()
    ref = [token_logprobs(peft, p) for p in prompts()]
    compare(before, ref, f"adapter_effect_{out.name}", tol_mean=99.0, tol_max=99.0)  # how far training moved it
    merged = peft.merge_and_unload().eval()
    got = [token_logprobs(merged, p) for p in prompts()]
    check = compare(ref, got, f"merge_{out.name}", tol_mean=2e-2, tol_max=0.3)
    out.mkdir(parents=True, exist_ok=True)
    merged.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)  # inv_freq is never saved (D19)
    copy_tokenizer(out)
    if not check["ok"]:
        sys.exit("the merged model disagrees with the adapter model; not serving it")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("base", "merge"))
    ap.add_argument("--source", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--base", default=str(ROOT / "runs" / "models" / "base"))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "base":
        export_base(a.source, Path(a.out))
    else:
        merge(Path(a.base), Path(a.adapter), Path(a.out))


if __name__ == "__main__":
    main()
