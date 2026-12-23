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
from dora.train_dora_peft import FastDoraLinearLayer, init_magnitude, use_fast_layers  # noqa: E402

R, ALPHA = 4, 8


def tiny_dora(dtype=torch.float32, dropout=0.0):
    """(base model, the same model with DoRA on q_proj and v_proj)"""
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    base = LlamaForCausalLM(cfg).to(dtype).eval()
    config = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=dropout,
                        target_modules=["q_proj", "v_proj"], use_dora=True)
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


@pytest.mark.parametrize("training", [True, False])
def test_fast_layers_match_peft(training):
    """Same output and same gradients as PEFT's own DoRA layers, with dropout on (training) and off."""
    _, peft_model = tiny_dora(dropout=0.3)
    init_magnitude(peft_model)
    with torch.no_grad():
        for m in dora_layers(peft_model):  # move away from the start, where B = 0 and m = ||W0||
            m.lora_B["default"].weight.normal_(0, 0.02)
            m.lora_magnitude_vector["default"].weight.mul_(1.1)
    fast_model = copy.deepcopy(peft_model)
    assert use_fast_layers(fast_model) == len(dora_layers(fast_model)) == 2 * 2

    x = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(1))
    logits, grads = [], []
    for model in (peft_model, fast_model):
        model.train(training)
        torch.manual_seed(2)  # same dropout masks
        out = model(input_ids=x, labels=x)
        out.loss.backward()
        logits.append(out.logits.detach())
        grads.append({n: p.grad for n, p in model.named_parameters() if p.requires_grad})
    assert torch.allclose(logits[0], logits[1], atol=1e-5)
    assert grads[0].keys() == grads[1].keys()
    for name, grad in grads[0].items():
        assert grad.abs().max() > 0, name
        assert torch.allclose(grad, grads[1][name], rtol=1e-3, atol=1e-6), name


def test_fast_layers_run_the_second_base_product_in_bf16():
    _, model = tiny_dora(torch.bfloat16, dropout=0.3)
    init_magnitude(model)
    use_fast_layers(model)
    layer = dora_layers(model)[0].train()
    dtypes = []
    layer.get_base_layer().register_forward_hook(lambda mod, args, out: dtypes.append(args[0].dtype))
    layer(torch.randn(3, layer.in_features, dtype=torch.bfloat16)).sum().backward()
    assert dtypes == [torch.bfloat16] * 2  # W0 x and W0 dropout(x)
    for p in (layer.lora_A["default"].weight, layer.lora_B["default"].weight,
              layer.lora_magnitude_vector["default"].weight):
        assert p.dtype == p.grad.dtype == torch.float32


def train_steps(model, params, layers, foreach, reuse, steps=3):
    """A few AdamW steps like common.run(): dropout and gradient checkpointing on."""
    if not reuse:  # forget the stored norm before every forward
        for m in layers:
            m.register_forward_pre_hook(lambda mod, args: setattr(mod.lora_magnitude_vector["default"], "_norm_key", None))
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
    original = FastDoraLinearLayer.get_lora_weight
    monkeypatch.setattr(FastDoraLinearLayer, "get_lora_weight", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    results = []
    for reuse in (True, False):
        _, model = tiny_dora(dropout=0.3)
        init_magnitude(model)
        use_fast_layers(model)
        base = model.get_base_model()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        layers = dora_layers(model)
        params = [p for p in model.parameters() if p.requires_grad]
        calls.clear()
        logits = train_steps(model, params, layers, foreach, reuse)
        # reuse: once per step + once for evaluation; otherwise forward + recomputation in backward
        assert len(calls) == len(layers) * ((3 + 1) if reuse else (3 * 2 + 1))
        results.append([logits, *(p.detach() for p in params)])
    for with_reuse, without in zip(*results):
        assert torch.equal(with_reuse, without)
