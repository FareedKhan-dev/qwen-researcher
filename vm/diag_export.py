"""vm/diag_export.py: why the text-only export disagreed with the original (VM, training venv).

Prints the dtypes the original checkpoint stores, the dtypes from_pretrained keeps in memory, the attention
and kernel settings of both models, then compares the original against two exports built differently.
"""

import collections
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vm"))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration  # noqa: E402

import export  # noqa: E402

snap = glob.glob(os.path.expanduser("~/qr/.hf-home/hub/models--Qwen--Qwen3.5-4B/snapshots/*/"))[0]
stored = collections.Counter()
for f in sorted(glob.glob(snap + "*.safetensors")):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            t = s.get_slice(k).get_dtype()
            stored[t] += 1
            if t != "BF16" and "visual" not in k:
                print("stored non-bf16:", k, t)
print("stored dtypes:", dict(stored))

vl = Qwen3_5ForConditionalGeneration.from_pretrained(snap, torch_dtype=torch.bfloat16).to("cuda").eval()
lm = vl.model.language_model
mem = collections.Counter(str(p.dtype) for p in lm.parameters())
print("VL language-model params in memory:", dict(mem))
print("VL fp32 params:", [n for n, p in lm.named_parameters() if p.dtype != torch.bfloat16][:8])
print("keep_in_fp32:", getattr(Qwen3_5ForCausalLM, "_keep_in_fp32_modules", None),
      getattr(Qwen3_5ForConditionalGeneration, "_keep_in_fp32_modules", None))
print("attn impl: VL", vl.config._attn_implementation, "| text", vl.config.text_config._attn_implementation)
cfg = AutoConfig.from_pretrained(snap).text_config
print("text rope:", getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None))

ref = [export.token_logprobs(vl, p) for p in export.prompts()]

# A: the failing recipe (cast everything to bf16)
cfg.architectures = ["Qwen3_5ForCausalLM"]
a = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
a.model.load_state_dict(lm.state_dict(), strict=True)
a.tie_weights()
a.to("cuda").eval()
print("A attn impl:", a.config._attn_implementation)
export.compare(ref, [export.token_logprobs(a, p) for p in export.prompts()], "diag_A_cast_all", 1e-3, 5e-2)

# B: every parameter and buffer keeps the dtype the original holds in memory
sd = lm.state_dict()
for n, t in list(a.model.named_parameters()) + list(a.model.named_buffers()):
    if n in sd and t.dtype != sd[n].dtype:
        t.data = t.data.to(sd[n].dtype)
a.model.load_state_dict(sd, strict=True)
print("B fp32 params:", [n for n, p in a.model.named_parameters() if p.dtype != torch.bfloat16][:8])
export.compare(ref, [export.token_logprobs(a, p) for p in export.prompts()], "diag_B_keep_dtypes", 1e-3, 5e-2)

# C: B with the original's attention implementation and the same config object the original runs with
a.config._attn_implementation = vl.config.text_config._attn_implementation
a.model.config._attn_implementation = vl.config.text_config._attn_implementation
export.compare(ref, [export.token_logprobs(a, p) for p in export.prompts()], "diag_C_same_attn", 1e-3, 5e-2)

# D: the original against itself, run twice (the noise floor of the kernels)
export.compare(ref, [export.token_logprobs(vl, p) for p in export.prompts()], "diag_D_vl_twice", 1e-3, 5e-2)
