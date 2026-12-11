"""qrkit/student.py: Qwen3.5-4B read from its config: parameters by part, memory per token, the size of the LoRA.

Everything here is arithmetic on `config.json`, so no weight is loaded. A test builds the same model class on
PyTorch's meta device, which allocates nothing, and requires the same parameter count.
"""

from __future__ import annotations

import json

from . import config

CONFIG = config.RAW / "qwen35_4b_tok" / "config.json"
GIB = 2 ** 30


def text_config() -> dict:
    """The language model's part of the config (the vision tower is left out of this project)."""
    return json.loads(CONFIG.read_text(encoding="utf-8"))["text_config"]


def linear_shapes(c: dict) -> dict[str, dict[str, tuple[int, int]]]:
    """(inputs, outputs) of every linear projection, by the kind of block that holds it."""
    h, q, kv, d = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    key = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    val = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    return {
        "full_attention": {"q_proj": (h, q * d * 2), "k_proj": (h, kv * d), "v_proj": (h, kv * d),
                           "o_proj": (q * d, h)},  # q_proj is doubled: its second half gates the output
        "linear_attention": {"in_proj_qkv": (h, 2 * key + val), "in_proj_z": (h, val),
                             "in_proj_a": (h, c["linear_num_value_heads"]),
                             "in_proj_b": (h, c["linear_num_value_heads"]), "out_proj": (val, h)},
        "mlp": {"gate_proj": (h, c["intermediate_size"]), "up_proj": (h, c["intermediate_size"]),
                "down_proj": (c["intermediate_size"], h)},
    }


def small_params(c: dict) -> dict[str, int]:
    """The parameters outside the linear projections: norms, the short convolution, the decay terms."""
    conv = 2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + c["linear_num_value_heads"] * c["linear_value_head_dim"]
    return {"full_attention": 2 * c["head_dim"],  # q_norm and k_norm
            "linear_attention": conv * c["linear_conv_kernel_dim"] + 2 * c["linear_num_value_heads"] + c["linear_value_head_dim"],
            "layer norms": 2 * c["hidden_size"], "final norm": c["hidden_size"]}


def param_table(c: dict) -> list[dict]:
    """Parameters by part: one row per kind of block, then the embedding (shared with the output head)."""
    shapes, small, kinds = linear_shapes(c), small_params(c), c["layer_types"]
    rows = []
    for kind, label in (("full_attention", "gated attention"), ("linear_attention", "Gated DeltaNet")):
        per = sum(a * b for a, b in shapes[kind].values()) + small[kind]
        rows.append({"part": label, "layers": kinds.count(kind), "per_layer": per})
    mlp = sum(a * b for a, b in shapes["mlp"].values())
    rows.append({"part": "MLP", "layers": len(kinds), "per_layer": mlp})
    rows.append({"part": "layer norms", "layers": len(kinds), "per_layer": small["layer norms"]})
    rows.append({"part": "final norm", "layers": 1, "per_layer": small["final norm"]})
    rows.append({"part": "embedding, shared with the head", "layers": 1, "per_layer": c["vocab_size"] * c["hidden_size"]})
    for r in rows:
        r["total"] = r["layers"] * r["per_layer"]
    return rows


def kv_bytes_per_token(c: dict, layers: int | None = None, bytes_per_value: int = 2) -> int:
    """What one token adds to the cache: a key and a value per KV head, in every full-attention layer."""
    n = c["layer_types"].count("full_attention") if layers is None else layers
    return n * 2 * c["num_key_value_heads"] * c["head_dim"] * bytes_per_value


def state_bytes(c: dict) -> int:
    """The recurrent state of one sequence, whatever its length: one key-by-value matrix per value head in
    every Gated DeltaNet layer, in fp32, plus the short convolution's last inputs in bf16."""
    n = c["layer_types"].count("linear_attention")
    matrix = c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"] * 4
    conv = (2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + c["linear_num_value_heads"] * c["linear_value_head_dim"])
    return n * (matrix + conv * (c["linear_conv_kernel_dim"] - 1) * 2)


def sequence_bytes(c: dict, tokens: int, hybrid: bool = True) -> int:
    """Cache held by one sequence of `tokens` tokens; with hybrid=False, as if all 32 layers were attention."""
    if not hybrid:
        return tokens * kv_bytes_per_token(c, layers=len(c["layer_types"]))
    return tokens * kv_bytes_per_token(c) + state_bytes(c)


def lora_params(c: dict, r: int = config.LORA_R) -> dict[str, int]:
    """Trainable parameters of a rank-r LoRA on every linear projection: r x (inputs + outputs) each."""
    kinds = c["layer_types"]
    count = {"full_attention": kinds.count("full_attention"), "linear_attention": kinds.count("linear_attention"),
             "mlp": len(kinds)}
    return {f"{block}.{name}": count[block] * r * (a + b)
            for block, projs in linear_shapes(c).items() for name, (a, b) in projs.items()}


def training_memory(c: dict, tokens: int, r: int = config.LORA_R) -> dict[str, float]:
    """What training holds in GiB, part by part, before the peak inside one layer is added: bf16 weights, the
    LoRA with its gradient and two AdamW moments in fp32, and one saved activation per layer."""
    weights = sum(row["total"] for row in param_table(c)) * 2
    lora = sum(lora_params(c, r).values()) * 4 * 4
    saved = (len(c["layer_types"]) + 1) * tokens * c["hidden_size"] * 2
    return {"weights (bf16)": weights / GIB, "LoRA, gradients, AdamW (fp32)": lora / GIB,
            "one activation per layer": saved / GIB}


def logits_gib(c: dict, positions: int, bytes_per_value: int = 4) -> float:
    """A full table of logits for `positions` tokens, in GiB."""
    return positions * c["vocab_size"] * bytes_per_value / GIB
