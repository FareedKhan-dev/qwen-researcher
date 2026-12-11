"""tests/test_selective_loss.py: the training loss on supervised positions only equals the full loss (tiny CPU model)."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vm"))
import train_lora  # noqa: E402


def _tiny():
    cfg = AutoConfig.from_pretrained(str(ROOT / "data" / "raw" / "qwen35_4b_tok")).text_config
    cfg.update({"vocab_size": 300, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"], "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 16, "linear_num_value_heads": 2, "linear_num_key_heads": 2,
                "linear_key_head_dim": 8, "linear_value_head_dim": 8, "tie_word_embeddings": True})
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).float().eval()


def test_selective_loss_equals_full_loss_and_its_gradient():
    model = _tiny()
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 300, 57)
    mask = (rng.random(57) < 0.4).astype(np.uint8)
    mask[0] = 1  # position 0 can never be a target; the loss must ignore it
    weight = model.get_input_embeddings().weight

    sel, n = train_lora.selective_loss(model.model, weight, ids, mask, torch, checkpoint, device="cpu", chunk=5)
    sel.backward()
    g_sel = model.model.layers[0].linear_attn.in_proj_qkv.weight.grad.clone()
    model.zero_grad()

    logits = model(input_ids=torch.as_tensor(ids)[None]).logits[0, :-1].float()
    labels = torch.as_tensor(ids[1:]).clone()
    labels[torch.as_tensor(mask[1:]) == 0] = -100
    full = torch.nn.functional.cross_entropy(logits, labels, reduction="sum", ignore_index=-100)
    full.backward()
    g_full = model.model.layers[0].linear_attn.in_proj_qkv.weight.grad

    assert n == int(mask[1:].sum())
    assert torch.allclose(sel, full, rtol=1e-5, atol=1e-4)
    assert torch.allclose(g_sel, g_full, rtol=1e-4, atol=1e-6)
