"""Checks for qlora/qlora_scratch.py on small tensors and a tiny random Llama (no download).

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
from lora.lora_scratch import inject_lora, load_lora, lora_modules, save_lora  # noqa: E402
from qlora.qlora_scratch import (  # noqa: E402
    BLOCK, FP8, NF4, NF4Linear, dequantize_nf4, dequantize_scales, normal_float, quantize_model, quantize_nf4,
    quantize_scales,
)

R, ALPHA = 4, 8


def weights(rows=128, cols=256, dtype=torch.float32):
    """Normal weights with a different size per row, so that the block scales differ."""
    g = torch.Generator().manual_seed(0)
    return (torch.randn(rows, cols, generator=g) * torch.linspace(0.01, 0.1, rows)[:, None]).to(dtype)


def tiny_llama(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg).to(dtype).eval()


def inputs():
    return torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(1))


def test_nf4_values_are_normal_quantiles():
    """The construction from N(0, 1) gives the 16 values listed in the paper."""
    assert torch.allclose(normal_float(4), NF4, atol=1e-5)
    assert (NF4 == 0).sum() == 1


def test_every_weight_gets_the_nearest_nf4_value():
    W = weights()
    packed, c2 = quantize_nf4(W)
    blocks = W.view(-1, BLOCK)
    assert torch.equal(c2, blocks.abs().amax(dim=1))
    scaled = blocks / c2[:, None]
    nearest = NF4[(scaled[..., None] - NF4).abs().argmin(dim=-1)] * c2[:, None]
    assert torch.allclose(dequantize_nf4(packed, c2, W.shape, W.dtype), nearest.view_as(W), atol=1e-7)


def test_zero_stays_exactly_zero():
    W = weights()
    W[:, ::3] = 0
    W[0] = 0  # whole blocks of zeros
    out = NF4Linear(linear(W)).dequantize()
    assert (out[W == 0] == 0).all() and torch.isfinite(out).all()


def test_double_quantization_keeps_the_scales():
    c2 = quantize_nf4(weights())[1]
    q, c1, mean = quantize_scales(c2)
    assert q.dtype == torch.uint8 and q.numel() == c2.numel() and c1.numel() == 2  # 512 scales / 256
    # off by at most half of the widest gap between FP8 values
    half_gap = (FP8[1:] - FP8[:-1]).max() / 2
    assert half_gap < 0.0071
    assert (dequantize_scales(q, c1, mean) - c2).abs().max() <= c1.max() * half_gap + 1e-7


def test_fp8_values_match_bitsandbytes():
    bnb = pytest.importorskip("bitsandbytes")
    assert FP8.numel() == 256 and (FP8 == 0).sum() == 1
    assert torch.equal(FP8, bnb.functional.create_dynamic_map())


def linear(W, bias=False):
    layer = torch.nn.Linear(W.shape[1], W.shape[0], bias=bias, dtype=W.dtype, device=W.device)
    with torch.no_grad():
        layer.weight.copy_(W)
    return layer


def test_memory_is_about_4_bits_per_weight():
    W = weights(512, 1024)
    layer = NF4Linear(linear(W))
    stored = sum(t.numel() * t.element_size() for t in [*layer.parameters(), *layer.buffers()])
    assert stored * 8 / W.numel() == pytest.approx(4 + 8 / 64 + 32 / (64 * 256), abs=1e-3)


def test_size_not_a_multiple_of_the_block():
    W = weights(3, 50)
    out = NF4Linear(linear(W)).dequantize()
    assert out.shape == W.shape and (out - W).abs().max() < 0.2 * W.abs().max()


@pytest.mark.parametrize("bias", [False, True])
def test_layer_matches_a_linear_layer_with_the_dequantized_weight(bias):
    """Same output and same gradient for x; no gradient for the 4-bit weight."""
    layer = NF4Linear(linear(weights(), bias=bias))
    ref = linear(layer.dequantize(), bias=bias)
    if bias:
        ref.bias.data.copy_(layer.bias)
    x1 = torch.randn(2, 5, 256, generator=torch.Generator().manual_seed(3)).requires_grad_()
    x2 = x1.detach().clone().requires_grad_()
    y1, y2 = layer(x1), ref(x2)
    assert torch.allclose(y1, y2, atol=1e-6)
    y1.pow(2).sum().backward()
    y2.pow(2).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    assert all(p.grad is None for p in layer.parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shape", [(128, 256), (512, 1024)])
def test_matches_bitsandbytes(shape, device, dtype):
    """The same 4-bit indices, 8-bit scales, and weights after unpacking as bitsandbytes.

    On the GPU, where training runs, everything must be equal. On the CPU, bitsandbytes finds the FP8
    index with a rounded lookup table, so a scale halfway between two values may go to the other one.
    """
    bnb = pytest.importorskip("bitsandbytes")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    W = weights(*shape, dtype=dtype).to(device)
    packed, state = bnb.functional.quantize_4bit(W, blocksize=64, compress_statistics=True, quant_type="nf4")
    layer = NF4Linear(linear(W))
    assert torch.equal(layer.weight, packed.view(-1))
    same = layer.q_scales == state.absmax
    if device == "cuda":
        assert same.all()
    else:
        off = (FP8[layer.q_scales.int()] - FP8[state.absmax.int()]).abs().max()
        assert same.float().mean() > 0.99 and off < 0.0142  # at most one step between FP8 values
    ref = bnb.functional.dequantize_4bit(packed, state, quant_type="nf4").float()
    # bf16 keeps 8 significant bits: a last-bit difference in fp32 can round to the neighbour
    rtol = 1e-5 if dtype == torch.float32 else 2 ** -7
    ours = layer.dequantize().float().view(-1, BLOCK)[same]  # the blocks with the same scale
    assert torch.allclose(ours, ref.view(-1, BLOCK)[same], rtol=rtol, atol=1e-7)


def test_quantize_model_replaces_everything_but_lm_head():
    model = tiny_llama()
    total = count_parameters(model)[1]
    assert quantize_model(model) == 2 * 7  # q, k, v, o, gate, up, down per layer
    assert not isinstance(model.lm_head, NF4Linear)
    assert count_parameters(model)[1] == total  # counted as weights, not as bytes


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_starts_identical_to_the_quantized_base(dtype):
    base = tiny_llama(dtype)
    quantize_model(base)
    model = copy.deepcopy(base)
    inject_lora(model, "q_proj,v_proj", r=R, alpha=ALPHA)
    x = inputs()
    assert torch.equal(base(x).logits, model(x).logits)
    assert all(m.lora_A.dtype == m.lora_B.dtype == torch.float32 for m in lora_modules(model))


def test_training_matches_lora_on_the_dequantized_model():
    """QLoRA = LoRA whose base weights are the unpacked 4-bit weights: same loss, same adapter
    gradients, with dropout and gradient checkpointing on as in the real run."""
    qlora = tiny_llama()
    quantize_model(qlora)
    lora = tiny_llama()
    for name, module in qlora.named_modules():
        if isinstance(module, NF4Linear):
            lora.get_submodule(name).weight.data.copy_(module.dequantize())
    losses, grads = [], []
    for model in (qlora, lora):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(1)  # same A
        inject_lora(model, "q_proj,k_proj,v_proj,up_proj,down_proj", r=R, alpha=ALPHA, dropout=0.3)
        with torch.no_grad():
            for m in lora_modules(model):
                m.lora_B.normal_(0, 0.02, generator=torch.Generator().manual_seed(4))
        model.train()
        torch.manual_seed(2)  # same dropout masks
        loss = model(input_ids=inputs(), labels=inputs()).loss
        loss.backward()
        losses.append(loss.detach())
        grads.append({n: p.grad for n, p in model.named_parameters() if p.requires_grad})
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert torch.allclose(losses[0], losses[1], atol=1e-6)
    assert len(grads[0]) == 2 * 2 * 5 and grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        assert grads[0][name].abs().max() > 0, name
        assert torch.allclose(grads[0][name], grads[1][name], rtol=1e-3, atol=1e-6), name


def test_save_and_load(tmp_path):
    base = tiny_llama()
    quantize_model(base)
    trained, loaded = copy.deepcopy(base), copy.deepcopy(base)
    for model in (trained, loaded):
        inject_lora(model, "q_proj,v_proj", r=R, alpha=ALPHA)
    with torch.no_grad():
        for m in lora_modules(trained):
            m.lora_B.normal_(0, 0.02)
    path = str(tmp_path / "lora_adapter.pt")
    save_lora(trained, path)
    assert len(torch.load(path)) == 2 * len(lora_modules(trained))  # only A and B
    load_lora(loaded, path)
    x = inputs()
    assert torch.equal(trained(x).logits, loaded(x).logits)
