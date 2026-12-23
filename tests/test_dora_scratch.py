"""Checks for dora/dora_scratch.py on a tiny random Llama (CPU, no download, a few seconds).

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
from dora.dora_scratch import DoRALinear, dora_modules, inject_dora, load_dora, save_dora  # noqa: E402
from lora.lora_scratch import merge_lora  # noqa: E402

R, ALPHA = 4, 8


def tiny_llama(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg).to(dtype).eval()


def inputs():
    return torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(1))


def randomize(model):
    """Move away from the start, where B = 0 and m = ||W0||."""
    with torch.no_grad():
        for m in dora_modules(model):
            m.lora_B.normal_(0, 0.02)
            m.magnitude.mul_(1.1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_starts_identical_to_base(dtype):
    """B = 0 and m = ||W0|| -> output equals the base model at step 0."""
    base = tiny_llama(dtype)
    model = copy.deepcopy(base)
    inject_dora(model, "q_proj,v_proj", r=R, alpha=ALPHA)
    x = inputs()
    assert torch.equal(base(x).logits, model(x).logits)
    for m in dora_modules(model):
        assert m.magnitude.dtype == m.lora_A.dtype == m.lora_B.dtype == torch.float32


def test_trainable_count_is_lora_plus_one_magnitude_per_output():
    model = tiny_llama()
    inject_dora(model, "q_proj,v_proj", r=R, alpha=ALPHA)
    assert len(dora_modules(model)) == 2 * 2
    expected = sum(R * (m.base.in_features + m.base.out_features) + m.base.out_features for m in dora_modules(model))
    assert count_parameters(model)[0] == expected


@pytest.mark.parametrize("bias", [False, True])
def test_layer_output_matches_the_paper_formula(bias):
    """h = m * V' / ||V'|| x, with V' = W0 + (alpha / r) B A"""
    torch.manual_seed(0)
    layer = DoRALinear(torch.nn.Linear(16, 8, bias=bias), r=R, alpha=ALPHA)
    x = torch.randn(3, 16)
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.1)
        layer.magnitude.mul_(1.1)
        V = layer.base.weight + ALPHA / R * layer.lora_B @ layer.lora_A
        W = layer.magnitude[:, None] * V / V.norm(dim=1, keepdim=True)
        expected = x @ W.T + (layer.base.bias if bias else 0)
        assert torch.allclose(layer(x), expected, atol=1e-5)


def test_merge_matches_unmerged():
    model = tiny_llama()
    inject_dora(model, "all-linear", r=R, alpha=ALPHA)
    randomize(model)
    x = inputs()
    before = model(x).logits
    merge_lora(model, unload=True)
    assert not dora_modules(model)
    assert torch.allclose(before, model(x).logits, atol=1e-5)


def test_save_and_load(tmp_path):
    base = tiny_llama()
    trained, loaded = copy.deepcopy(base), copy.deepcopy(base)
    for model in (trained, loaded):
        inject_dora(model, "q_proj,v_proj", r=R, alpha=ALPHA)
    randomize(trained)
    path = str(tmp_path / "dora_adapter.pt")
    save_dora(trained, path)
    assert len(torch.load(path)) == 3 * len(dora_modules(trained))  # only A, B and m
    load_dora(loaded, path)
    x = inputs()
    assert torch.equal(trained(x).logits, loaded(x).logits)


@pytest.mark.parametrize("training", [True, False])
def test_matches_peft(training):
    """Same A, B, m -> same output and gradients as PEFT DoRA, with dropout on (training) and off."""
    peft = pytest.importorskip("peft")
    base = tiny_llama()
    ours = copy.deepcopy(base)
    inject_dora(ours, "q_proj,v_proj", r=R, alpha=ALPHA, dropout=0.3)
    randomize(ours)
    ref = peft.get_peft_model(copy.deepcopy(base), peft.LoraConfig(
        r=R, lora_alpha=ALPHA, lora_dropout=0.3, target_modules=["q_proj", "v_proj"], use_dora=True))

    ref_mods = {n.replace("base_model.model.", ""): m for n, m in ref.named_modules()}
    pairs = []  # (name, our parameter, PEFT's parameter)
    for name, mine in ours.named_modules():
        if isinstance(mine, DoRALinear):
            other = ref_mods[name]
            pairs += [(f"{name}.A", mine.lora_A, other.lora_A["default"].weight),
                      (f"{name}.B", mine.lora_B, other.lora_B["default"].weight),
                      (f"{name}.m", mine.magnitude, other.lora_magnitude_vector["default"].weight)]
    assert len(pairs) == 3 * 2 * 2
    with torch.no_grad():
        for _, p, q in pairs:
            q.copy_(p)

    x = inputs()
    logits = []
    for model in (ours, ref):
        model.train(training)
        torch.manual_seed(2)  # same dropout masks
        out = model(input_ids=x, labels=x)
        out.loss.backward()
        logits.append(out.logits.detach())
    assert torch.allclose(logits[0], logits[1], atol=1e-5)
    for name, p, q in pairs:
        assert p.grad.abs().max() > 0, name
        assert torch.allclose(p.grad, q.grad, rtol=1e-3, atol=1e-6), name
    assert all(p.grad is None for p in ours.parameters() if not p.requires_grad)


def train_steps(model, params, layers, foreach, reuse, steps=3):
    """A few AdamW steps like common.run(): dropout and gradient checkpointing on."""
    if not reuse:  # forget the stored norm before every forward
        for m in layers:
            m.register_forward_pre_hook(lambda mod, args: setattr(mod, "_norm_key", None))
    optimizer = torch.optim.AdamW(params, lr=1e-2, foreach=foreach)
    x = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(1))
    model.train()
    torch.manual_seed(2)  # same dropout masks
    for _ in range(steps):
        model(input_ids=x, labels=x).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    with torch.no_grad():
        return model(input_ids=x).logits


@pytest.mark.parametrize("foreach", [False, True])  # True is what AdamW uses on the GPU
def test_reusing_the_norm_does_not_change_training(monkeypatch, foreach):
    """Same weights and same evaluation output as computing ||V'|| in every forward, with half the work."""
    calls = []
    original = DoRALinear.delta_weight
    monkeypatch.setattr(DoRALinear, "delta_weight", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    results = []
    for reuse in (True, False):
        model = tiny_llama()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        inject_dora(model, "q_proj,v_proj", r=R, alpha=ALPHA, dropout=0.3)
        layers = dora_modules(model)
        params = [p for p in model.parameters() if p.requires_grad]
        calls.clear()
        logits = train_steps(model, params, layers, foreach, reuse)
        # reuse: once after each optimizer step (the first step uses the norm from __init__);
        # otherwise forward + recomputation in backward for each step, and once for evaluation
        assert len(calls) == len(layers) * (3 if reuse else (3 * 2 + 1))
        results.append([logits, *(p.detach() for p in params)])
    for with_reuse, without in zip(*results):
        assert torch.equal(with_reuse, without)


def test_norm_is_recomputed_after_loading_an_adapter(tmp_path):
    base = tiny_llama()
    trained, loaded = copy.deepcopy(base), copy.deepcopy(base)
    for model in (trained, loaded):
        inject_dora(model, "q_proj,v_proj", r=R, alpha=ALPHA)
    randomize(trained)
    x = inputs()
    loaded(x)  # stores ||V'|| of the untrained adapter
    path = str(tmp_path / "dora_adapter.pt")
    save_dora(trained, path)
    load_dora(loaded, path)
    assert torch.equal(trained(x).logits, loaded(x).logits)
