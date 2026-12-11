"""vm/diag_export2.py: what the vision-language wrapper passes to the text model that a plain call does not."""

import glob
import inspect
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vm"))

import torch  # noqa: E402
from transformers import Qwen3_5ForConditionalGeneration  # noqa: E402

import export  # noqa: E402

snap = glob.glob(os.path.expanduser("~/qr/.hf-home/hub/models--Qwen--Qwen3.5-4B/snapshots/*/"))[0]
vl = Qwen3_5ForConditionalGeneration.from_pretrained(snap, torch_dtype=torch.bfloat16).to("cuda").eval()
lm = vl.model.language_model
ids = export.prompts()[0]
x = torch.as_tensor(ids, device="cuda")[None]

seen = {}
orig_forward = lm.forward


def spy(*args, **kw):
    for k, v in kw.items():
        if torch.is_tensor(v):
            seen[k] = v.detach().clone()
        elif v is not None and k not in ("past_key_values",):
            seen[k] = v
    return orig_forward(*args, **kw)


lm.forward = spy
with torch.no_grad():
    full = vl(input_ids=x).logits[0].float()
lm.forward = orig_forward
print("wrapper passed to the text model:", {k: (tuple(v.shape), str(v.dtype)) if torch.is_tensor(v) else v
                                            for k, v in seen.items()})
pos = seen.get("position_ids")
if pos is not None:
    print("position_ids shape", tuple(pos.shape))
    for r in range(pos.shape[0]):
        row = pos[r, 0] if pos.ndim == 3 else pos[r]
        print(f"  row {r}: first {row[:6].tolist()} last {row[-3:].tolist()} max {int(row.max())}")
print("get_rope_index signature:", inspect.signature(vl.model.get_rope_index) if hasattr(vl.model, "get_rope_index") else None)

with torch.no_grad():
    plain = vl.lm_head(lm(input_ids=x).last_hidden_state)[0].float()
    same_pos = vl.lm_head(lm(inputs_embeds=seen["inputs_embeds"] if "inputs_embeds" in seen else None,
                             input_ids=None if "inputs_embeds" in seen else x,
                             position_ids=pos).last_hidden_state)[0].float() if pos is not None else None


def lp(logits):
    t = torch.as_tensor(ids[1:], device="cuda")
    return torch.log_softmax(logits[:-1], -1).gather(1, t[:, None])[:, 0]


a, b = lp(full), lp(plain)
d = (a - b).abs()
print(f"wrapper vs plain text call: mean {d.mean():.5f} max {d.max():.5f}")
for lo, hi in ((0, 8), (8, 64), (64, 256), (256, 1023)):
    print(f"  positions {lo}-{hi}: mean {d[lo:hi].mean():.5f}")
if same_pos is not None:
    print(f"wrapper vs text call with the wrapper's position_ids: mean {(a - lp(same_pos)).abs().mean():.5f}")
tok = [i for i in ids if i >= 248000]
print("special ids in the prompt (>= 248000):", sorted(set(tok))[:20])
print("image/video token ids:", getattr(vl.config, "image_token_id", None), getattr(vl.config, "video_token_id", None),
      getattr(vl.config, "vision_start_token_id", None))
