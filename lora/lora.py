"""LoRA from scratch (no PEFT).

Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language Models"

    h = W0 x + (alpha / r) * B A x

    W0 : d x k  frozen pretrained weight (nn.Linear.weight)
    A  : r x k  trainable, Kaiming-uniform init
    B  : d x r  trainable, zero init  ->  BA = 0 at step 0, so the model starts identical to the base model
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear and adds a low-rank update B A next to it."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("r must be a positive integer")

        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

        # W0 (and bias) stay frozen.
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        d, k = base.out_features, base.in_features
        device = base.weight.device
        # Adapters are kept in FP32 for stable updates, even when W0 is BF16.
        self.lora_A = nn.Parameter(torch.empty(r, k, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(d, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)  # W0 x
        if self.merged:
            return out
        h = self.dropout(x).to(self.lora_A.dtype)
        delta = (h @ self.lora_A.T) @ self.lora_B.T  # B (A x): k -> r -> d
        return out + (delta * self.scaling).to(out.dtype)

    def delta_weight(self) -> torch.Tensor:
        """ΔW = (alpha / r) * B A, shape d x k."""
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """W = W0 + ΔW. After this, inference costs the same as the base model."""
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}, scaling={self.scaling:g}, merged={self.merged}"


def _target_names(model: nn.Module, target_modules: str | Iterable[str]) -> set[str]:
    """Return the attribute names of nn.Linear children to wrap."""
    if target_modules == "all-linear":
        names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}
        names.discard("lm_head")  # the output layer is not adapted
        return names
    if isinstance(target_modules, str):
        target_modules = [t.strip() for t in target_modules.split(",") if t.strip()]
    return set(target_modules)


def inject_lora(
    model: nn.Module,
    target_modules: str | Iterable[str] = ("q_proj", "v_proj"),
    r: int = 8,
    alpha: float = 16,
    dropout: float = 0.0,
) -> list[str]:
    """Freeze every parameter, then replace matching nn.Linear layers with LoRALinear.

    target_modules: names such as "q_proj,v_proj" (LoRA paper setting) or "all-linear" (QLoRA setting).
    Returns the full names of the wrapped layers.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    targets = _target_names(model, target_modules)
    wrapped = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped.append(f"{parent_name}.{child_name}" if parent_name else child_name)
    if not wrapped:
        raise ValueError(f"no nn.Linear matched target_modules={sorted(targets)}")
    return wrapped


def lora_modules(model: nn.Module) -> list[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total). LoRA adds r * (d + k) per wrapped layer."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter weights (tens of MB), not the base model."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def save_lora(model: nn.Module, path: str) -> None:
    torch.save(lora_state_dict(model), path)


def load_lora(model: nn.Module, path: str) -> None:
    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "lora_" in k]
    if missing or unexpected:
        raise RuntimeError(f"adapter mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")


@torch.no_grad()
def merge_lora(model: nn.Module, unload: bool = True) -> nn.Module:
    """Merge every adapter into W0. With unload=True, LoRALinear is replaced by the plain nn.Linear."""
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                if unload:
                    setattr(parent, child_name, child.base)
    return model
