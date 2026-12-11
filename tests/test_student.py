"""The student's arithmetic against the real model class, built on the meta device (no weight is allocated)."""

import pytest

from qrkit import paper, student

pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(not student.CONFIG.exists(), reason="the student's config is not downloaded")


def _meta_model():
    import torch
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    cfg = AutoConfig.from_pretrained(str(student.CONFIG.parent)).text_config
    with torch.device("meta"):
        return Qwen3_5ForCausalLM(cfg)


def test_parameters_match_the_model_class():
    model = _meta_model()
    model.tie_weights()
    real = sum(p.numel() for p in model.parameters())  # parameters() yields a tied weight once
    ours = sum(r["total"] for r in student.param_table(student.text_config()))
    assert ours == real


def test_lora_size_matches_peft():
    peft = pytest.importorskip("peft")
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
               "out_proj", "gate_proj", "up_proj", "down_proj"]
    model = peft.get_peft_model(_meta_model(), peft.LoraConfig(r=8, lora_alpha=16, target_modules=targets))
    real = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert real == sum(student.lora_params(student.text_config(), r=8).values())


def test_memory_by_hand():
    c = student.text_config()
    assert student.kv_bytes_per_token(c) == 8 * 2 * 4 * 256 * 2 == 32768
    assert student.state_bytes(c) == 24 * (32 * 128 * 128 * 4 + 8192 * 3 * 2)
    assert student.sequence_bytes(c, 0, hybrid=False) == 0
    assert student.sequence_bytes(c, 1000, hybrid=False) == 4 * 1000 * 32768


def test_rq5_is_another_run():
    got = paper.rq5_implied()
    assert got["correct"] == 481 and got["accuracy"] == pytest.approx(57.94, abs=0.05)
    assert all(len(row) == 5 for row in paper.INCONSISTENCIES)
