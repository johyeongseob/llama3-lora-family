"""Sanity checks for lora/lora_scratch.py on a tiny random Llama (CPU, no download, a few seconds).

    python -m pytest tests/ -q
"""

import copy
import os
import sys

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import count_parameters  # noqa: E402
from lora.lora_scratch import LoRALinear, inject_lora, lora_modules, merge_lora  # noqa: E402


def tiny_llama():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg).eval()


def inputs():
    return torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(1))


def randomize_B(model):
    with torch.no_grad():
        for m in lora_modules(model):
            m.lora_B.normal_(0, 0.02)


def test_starts_identical_to_base():
    """B = 0 -> BA = 0 -> output equals the base model at step 0."""
    base = tiny_llama()
    lora = copy.deepcopy(base)
    inject_lora(lora, "q_proj,v_proj", r=4, alpha=8)
    x = inputs()
    assert torch.allclose(base(x).logits, lora(x).logits, atol=1e-6)


def test_trainable_count_matches_formula():
    """Each wrapped layer adds r * (d + k) parameters; everything else is frozen."""
    model = tiny_llama()
    r = 4
    expected = sum(r * (m.out_features + m.in_features)
                   for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in {"q_proj", "v_proj"})
    inject_lora(model, "q_proj,v_proj", r=r, alpha=8)
    trainable, _ = count_parameters(model)
    assert trainable == expected


def test_all_linear_skips_lm_head():
    model = tiny_llama()
    inject_lora(model, "all-linear", r=4, alpha=8)
    assert not isinstance(model.lm_head, LoRALinear)
    assert len(lora_modules(model)) == 2 * 7  # q, k, v, o, gate, up, down per layer


def test_only_adapters_get_gradients():
    model = tiny_llama()
    inject_lora(model, "q_proj,v_proj", r=4, alpha=8)
    randomize_B(model)
    model.train()
    x = inputs()
    model(x, labels=x).loss.backward()
    for n, p in model.named_parameters():
        if "lora_" in n:
            assert p.grad is not None and p.grad.abs().sum() > 0, n
        else:
            assert p.grad is None, n


def test_merge_matches_unmerged():
    """W0 + (alpha/r) BA gives the same output as W0 x + (alpha/r) B A x."""
    model = tiny_llama()
    inject_lora(model, "all-linear", r=4, alpha=8)
    randomize_B(model)
    x = inputs()
    before = model(x).logits
    merge_lora(model, unload=True)
    assert not lora_modules(model)
    assert torch.allclose(before, model(x).logits, atol=1e-5)


def test_matches_peft():
    """Same A, B, r, alpha -> same output as Hugging Face PEFT LoRA."""
    peft = pytest.importorskip("peft")
    base = tiny_llama()
    ours = copy.deepcopy(base)
    inject_lora(ours, "q_proj,v_proj", r=4, alpha=8)
    randomize_B(ours)

    ref = peft.get_peft_model(copy.deepcopy(base), peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
    ours_mods = dict(ours.named_modules())
    with torch.no_grad():
        for name, mod in ref.named_modules():
            if hasattr(mod, "lora_A") and isinstance(getattr(mod, "lora_A", None), torch.nn.ModuleDict):
                key = name.replace("base_model.model.", "")
                mine = ours_mods[key]
                mod.lora_A["default"].weight.copy_(mine.lora_A)
                mod.lora_B["default"].weight.copy_(mine.lora_B)
    x = inputs()
    assert torch.allclose(ours(x).logits, ref(x).logits, atol=1e-5)
