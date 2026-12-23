"""Checks for the DoRA setup on a tiny random Llama (CPU, no download, a few seconds).

    python -m pytest tests/ -q
"""

import copy
import os
import sys

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import count_parameters  # noqa: E402
from dora.train_dora_peft import init_magnitude  # noqa: E402

R, ALPHA = 4, 8


def tiny_dora(dtype=torch.float32):
    """(base model, the same model with DoRA on q_proj and v_proj)"""
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    base = LlamaForCausalLM(cfg).to(dtype).eval()
    config = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], use_dora=True)
    return base, get_peft_model(copy.deepcopy(base), config).eval()


def dora_layers(model):
    return [m for m in model.modules() if len(getattr(m, "lora_magnitude_vector", {})) > 0]


def test_magnitude_starts_at_the_fp32_norm_of_the_bf16_weight():
    _, model = tiny_dora(torch.bfloat16)
    assert init_magnitude(model) == len(dora_layers(model)) == 2 * 2
    for m in dora_layers(model):
        magnitude = m.lora_magnitude_vector["default"].weight
        assert magnitude.dtype == torch.float32 and magnitude.requires_grad
        assert torch.equal(magnitude, torch.linalg.norm(m.get_base_layer().weight.float(), dim=1))


def test_starts_identical_to_base():
    base, model = tiny_dora()
    init_magnitude(model)
    x = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(1))
    assert torch.allclose(base(x).logits, model(x).logits, atol=1e-5)


def test_trainable_count_is_lora_plus_one_magnitude_per_output():
    _, model = tiny_dora()
    expected = sum(R * (m.in_features + m.out_features) + m.out_features for m in dora_layers(model))
    assert count_parameters(model)[0] == expected


def test_layer_output_matches_the_paper_formula():
    """h = m * V' / ||V'|| x, with V' = W0 + (alpha / r) B A"""
    _, model = tiny_dora()
    init_magnitude(model)
    layer = dora_layers(model)[0]
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    m = layer.lora_magnitude_vector["default"].weight
    x = torch.randn(3, layer.in_features)
    with torch.no_grad():
        B.normal_(0, 0.02)
        m.mul_(1.1)
        V = layer.get_base_layer().weight + ALPHA / R * B @ A
        W = m[:, None] * V / V.norm(dim=1, keepdim=True)
        assert torch.allclose(layer(x), x @ W.T, atol=1e-5)
