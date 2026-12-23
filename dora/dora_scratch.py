"""DoRA from scratch (no PEFT), built on the from-scratch LoRA layer.

Liu et al., 2024, "DoRA: Weight-Decomposed Low-Rank Adaptation"

    V' = W0 + (alpha / r) * B A          direction: the LoRA weight
    h  = m * V' / ||V'|| x               magnitude: one trainable value per output

    W0   : d x k  frozen pretrained weight (nn.Linear.weight)
    A, B : r x k, d x r  trainable, as in LoRA (B = 0 at step 0)
    m    : d      trainable, starts at ||W0||  ->  h = W0 x at step 0, so the model starts identical to the base model

||.|| is the L2 norm of each row of the PyTorch weight (one row per output feature; the paper
writes the weight transposed and says "column"). ||V'|| is a constant in backward (paper section 4.3).
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from lora.lora_scratch import LoRALinear, _target_names


class DoRALinear(LoRALinear):
    """LoRALinear + a trainable magnitude vector m."""

    _norm_key = None  # which W0, A, B the stored ||V'|| belongs to
    _norm = None

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.0):
        super().__init__(base, r=r, alpha=alpha, dropout=dropout)
        # B = 0 here, so this is ||W0||. FP32, like A and B.
        self.magnitude = nn.Parameter(self.weight_norm().clone())

    @torch.no_grad()  # a constant in backward: no gradient flows through ||V'||
    def weight_norm(self) -> torch.Tensor:
        """||V'|| per output, in FP32. Computed once and reused until A or B changes.

        A and B change only in the optimizer step, but forward runs more often than that: twice per
        training step with gradient checkpointing, and for every generated token in evaluation.
        PyTorch raises _version at every in-place change (optimizer step, loading an adapter).
        """
        key = tuple((id(w), w._version) for w in (self.base.weight, self.lora_A, self.lora_B))
        if key != self._norm_key:
            self._norm = torch.linalg.norm(self.base.weight.float() + self.delta_weight(), dim=1)
            self._norm_key = key
        return self._norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """h = s * V' x with s = m / ||V'||, computed as

            W0 x  +  (s - 1) * W0 x~  +  s * (alpha / r) * B A x~         x~ = dropout(x)

        As in the official code (dora_simple=True) and PEFT, dropout acts on everything DoRA adds on
        top of W0 x, so training with dropout needs a second product with W0. Without dropout x~ = x.
        """
        out = self.base(x)  # W0 x
        if self.merged:
            return out
        s = self.magnitude / self.weight_norm()

        h = self.dropout(x.to(self.lora_A.dtype))
        if self.training and isinstance(self.dropout, nn.Dropout):
            base_out = self.base(h.to(self.base.weight.dtype))  # W0 x~, in W0's dtype
        else:
            base_out = out
        if self.base.bias is not None:  # m scales the weight only, not the bias
            base_out = base_out - self.base.bias

        delta = (h @ self.lora_A.T) @ self.lora_B.T * self.scaling  # (alpha / r) B A x~
        return (out + (s - 1) * base_out + s * delta).to(out.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        """W = m * V' / ||V'||. After this, inference costs the same as the base model."""
        if not self.merged:
            s = self.magnitude / self.weight_norm()
            V = self.base.weight.float() + self.delta_weight()
            self.base.weight.copy_(s[:, None] * V)  # copy_ converts back to W0's dtype
            self.merged = True


def inject_dora(
    model: nn.Module,
    target_modules: str | Iterable[str] = ("q_proj", "v_proj"),
    r: int = 8,
    alpha: float = 16,
    dropout: float = 0.0,
) -> list[str]:
    """Freeze every parameter, then replace matching nn.Linear layers with DoRALinear.

    Same as inject_lora(), with the DoRA layer. Returns the full names of the wrapped layers.
    To merge, use merge_lora() from lora/lora_scratch.py: it calls DoRALinear.merge().
    """
    for p in model.parameters():
        p.requires_grad_(False)

    targets = _target_names(model, target_modules)
    wrapped = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(parent, child_name, DoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped.append(f"{parent_name}.{child_name}" if parent_name else child_name)
    if not wrapped:
        raise ValueError(f"no nn.Linear matched target_modules={sorted(targets)}")
    return wrapped


def dora_modules(model: nn.Module) -> list[DoRALinear]:
    return [m for m in model.modules() if isinstance(m, DoRALinear)]


def dora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter weights (A, B and m), not the base model."""
    names = {f"{prefix}.{p}" for prefix, m in model.named_modules() if isinstance(m, DoRALinear)
             for p in ("lora_A", "lora_B", "magnitude")}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def save_dora(model: nn.Module, path: str) -> None:
    torch.save(dora_state_dict(model), path)


def load_dora(model: nn.Module, path: str) -> None:
    """Load A, B and m into a model already prepared with inject_dora()."""
    state = torch.load(path, map_location="cpu")
    expected = dora_state_dict(model).keys()
    if state.keys() != expected:
        raise RuntimeError(f"adapter mismatch: missing={sorted(expected - state.keys())[:5]} "
                           f"unexpected={sorted(state.keys() - expected)[:5]}")
    model.load_state_dict(state, strict=False)
