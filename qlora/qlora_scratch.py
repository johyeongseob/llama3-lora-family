"""QLoRA from scratch (no PEFT, no bitsandbytes).

Dettmers et al., 2023, "QLoRA: Efficient Finetuning of Quantized LLMs"

    h = dequant(W0_nf4) x + (alpha / r) * B A x

    W0   : frozen, stored in 4 bits (NF4), unpacked to the compute dtype (bf16) only for the matmul
    A, B : the same trainable adapter as LoRA (lora/lora_scratch.py), attached to the 4-bit layers

This file holds only what QLoRA adds to LoRA:
    1. NF4                 16 values placed at the quantiles of a normal distribution
    2. double quantization the scale of every block of 64 weights is itself stored in 8 bits
    3. MatMulNF4           matmul with a 4-bit weight; backward reaches x, never W0
    4. quantize_model()    replaces the nn.Linear layers with NF4Linear

Usage: quantize_model(model), then inject_lora(model, ...) from lora/lora_scratch.py.
The storage layout and rounding follow bitsandbytes, so both give the same 4-bit weights.
"""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = 64         # weights that share one scale c2 (paper: 64)
SCALE_BLOCK = 256  # scales c2 that share one second-level scale c1 (paper: 256)

# The 16 NF4 values, paper Appendix E. normal_float() shows where they come from.
NF4 = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=torch.float32)


def normal_float(k: int = 4, offset: float = 0.9677083) -> torch.Tensor:
    """The 2^k NormalFloat values: quantiles of N(0, 1), scaled to [-1, 1].

    Weights are roughly normal, so the values are placed where the weights are: dense near 0,
    sparse at the ends. The two sides are built separately so that 0 is exact:
    2^(k-1) - 1 negative values, 0, and 2^(k-1) positive values.
    offset: the outermost quantile. The quantile at 1 would be infinite; bitsandbytes uses this number.
    """
    half = 2 ** (k - 1)
    positive = torch.special.ndtri(torch.linspace(offset, 0.5, half + 1, dtype=torch.float64)[:-1])
    negative = -torch.special.ndtri(torch.linspace(offset, 0.5, half, dtype=torch.float64)[:-1])
    values = torch.cat([negative, torch.zeros(1, dtype=torch.float64), positive]).sort().values
    return (values / values.max()).float()


def float8() -> torch.Tensor:
    """The 256 values of the 8-bit float used for the scales (bitsandbytes' "dynamic" type).

    7 exponents; exponent e covers 10^(e-7) .. 10^(e-6) with 2^e evenly spaced values per sign,
    so the largest numbers get the most fraction bits. Plus exact 0 and 1.
    """
    values = [0.0, 1.0]
    for e in range(7):
        edges = torch.linspace(0.1, 1, 2 ** e + 1, dtype=torch.float32)
        middle = 10.0 ** (e - 6) * ((edges[:-1] + edges[1:]) / 2)
        values += middle.tolist() + (-middle).tolist()
    return torch.tensor(sorted(values), dtype=torch.float32)


FP8 = float8()


# ---------------------------------------------------------------------------
# Quantize / dequantize
# ---------------------------------------------------------------------------

def _nearest(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Index of the nearest entry of `values` (sorted): the interval between midpoints x falls into."""
    values = values.to(x.device)
    return torch.bucketize(x, (values[:-1] + values[1:]) / 2, out_int32=True).to(torch.uint8)


def _blocks(x: torch.Tensor, size: int) -> torch.Tensor:
    """Flatten to fp32 blocks of `size`, zero-padded at the end. Shape: (number of blocks, size)."""
    flat = x.reshape(-1).float()
    return F.pad(flat, (0, -flat.numel() % size)).view(-1, size)


@torch.no_grad()
def quantize_nf4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """weight -> (packed, c2)

    packed: uint8, two 4-bit indices into NF4 per byte
    c2:     fp32, the scale (largest absolute value) of each block of 64 weights
    """
    w = _blocks(weight, BLOCK)
    c2 = w.abs().amax(dim=1)
    scaled = (w * (1.0 / c2.clamp(min=1e-30))[:, None]).clamp(-1, 1)
    index = _nearest(scaled, NF4).view(-1)
    return (index[0::2] << 4) | index[1::2], c2


@torch.no_grad()
def quantize_scales(c2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Double quantization: c2 (fp32) -> (uint8 indices into FP8, c1, mean).

    Scales are all positive, so their mean is subtracted first to use both signs of FP8.
    Per weight: 32/64 = 0.5 bit  ->  8/64 + 32/(64 * 256) = 0.127 bit
    """
    mean = c2.mean()
    blocks = _blocks(c2 - mean, SCALE_BLOCK)
    c1 = blocks.abs().amax(dim=1)
    q = _nearest((blocks * (1.0 / c1.clamp(min=1e-30))[:, None]).clamp(-1, 1), FP8)
    return q.view(-1)[:c2.numel()].clone(), c1, mean


@functools.lru_cache(maxsize=None)
def _fp8_table(device: torch.device) -> torch.Tensor:
    return FP8.to(device)  # kept on the GPU: it is needed in every forward and backward


def dequantize_scales(q: torch.Tensor, c1: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """dequant(c1, c2) in the paper's equation 6."""
    return _fp8_table(q.device).index_select(0, q.int()) * c1.repeat_interleave(SCALE_BLOCK)[:q.numel()] + mean


@functools.lru_cache(maxsize=None)
def _byte_table(device: torch.device) -> torch.Tensor:
    """For each of the 256 bytes, the two NF4 values packed in it. Shape: (256, 2)."""
    byte = torch.arange(256)
    return torch.stack([NF4[byte >> 4], NF4[byte & 15]], dim=1).to(device)


@torch.no_grad()
def dequantize_nf4(packed: torch.Tensor, c2: torch.Tensor, shape, dtype: torch.dtype) -> torch.Tensor:
    """dequant(c2, W_nf4) in the paper's equation 6: look up the value, multiply by its block's scale."""
    w = _byte_table(packed.device).index_select(0, packed.int())
    w = w.view(-1, BLOCK).mul_(c2[:, None])
    rows, cols = shape
    return w.view(-1)[:rows * cols].view(rows, cols).to(dtype)


# ---------------------------------------------------------------------------
# The 4-bit layer
# ---------------------------------------------------------------------------

class MatMulNF4(torch.autograd.Function):
    """x W^T with W stored in 4 bits.

    A plain F.linear(x, W_bf16) would keep every unpacked bf16 weight alive until backward, and the
    memory saved by 4 bits would be lost. So the unpacked weight is dropped after the forward matmul
    and unpacked again in backward. backward gives dE/dx (needed to reach the adapters of earlier
    layers) and nothing for W: it is frozen.
    """

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        return F.linear(x, layer.dequantize(x.dtype))

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output @ ctx.layer.dequantize(grad_output.dtype), None


class NF4Linear(nn.Linear):
    """nn.Linear whose weight is stored as NF4 with double quantization.

    A subclass of nn.Linear, so inject_lora() finds and wraps it like any other linear layer.
    Memory per weight: 4 bits (index) + 0.127 bits (scales), instead of 16 in bf16.
    merge_lora() does not work on it: B A cannot be added to packed 4-bit indices.
    """

    def __init__(self, base: nn.Linear):
        nn.Module.__init__(self)  # skip nn.Linear.__init__, which would allocate a full weight
        self.in_features, self.out_features = base.in_features, base.out_features
        self.compute_dtype = base.weight.dtype
        packed, c2 = quantize_nf4(base.weight)
        q_scales, c1, mean = quantize_scales(c2)
        self.weight = nn.Parameter(packed, requires_grad=False)  # uint8, two weights per byte
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.register_buffer("q_scales", q_scales)
        self.register_buffer("c1", c1)
        self.register_buffer("scale_mean", mean)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """doubleDequant(c1, c2, W_nf4), equation 6: first the scales, then the weight."""
        c2 = dequantize_scales(self.q_scales, self.c1, self.scale_mean)
        return dequantize_nf4(self.weight, c2, (self.out_features, self.in_features), dtype or self.compute_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = MatMulNF4.apply(x.to(self.compute_dtype), self)
        if self.bias is not None:
            out = out + self.bias
        return out.to(x.dtype)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, nf4, compute_dtype={self.compute_dtype}"


def quantize_model(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> int:
    """Replace every nn.Linear except the output layer with NF4Linear. Returns the number of layers.

    As in QLoRA with bitsandbytes, all linear layers are quantized, also those without an adapter
    (o_proj, gate_proj). Embeddings, norms and lm_head keep their dtype.
    """
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, NF4Linear) and name not in skip:
                setattr(parent, name, NF4Linear(child))
                count += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # give the memory of the bf16 weights back
    return count
