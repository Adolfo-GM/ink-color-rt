"""Lightweight toggleable Conv2d LoRA adapter for Ink-Color."""
from __future__ import annotations
from pathlib import Path
import math
import torch
from torch import nn
import torch.nn.functional as F


class LoRAConv2d(nn.Module):
    """Wraps a frozen nn.Conv2d with a low-rank residual adapter that can be toggled on/off."""

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.enabled = True
        self.lora_scale = 1.0

        self.lora_a = nn.Conv2d(
            base.in_channels,
            rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=base.groups,
            bias=False,
        )
        self.lora_b = nn.Conv2d(rank, base.out_channels, kernel_size=1, bias=False)

        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled or self.lora_scale == 0.0:
            return out
        return out + self.lora_b(self.lora_a(x)) * (self.scaling * self.lora_scale)


def _replace_conv2d(module: nn.Module, rank: int, alpha: float) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRAConv2d):
            continue
        if isinstance(child, nn.Conv2d):
            setattr(module, name, LoRAConv2d(child, rank=rank, alpha=alpha))
            count += 1
        else:
            count += _replace_conv2d(child, rank=rank, alpha=alpha)
    return count


def inject_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> int:
    """Freeze all base parameters and wrap Conv2d layers with LoRAConv2d."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = _replace_conv2d(model, rank=rank, alpha=alpha)
    return n


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LoRAConv2d):
            params.extend([m.lora_a.weight, m.lora_b.weight])
    return params


def set_lora_enabled(model: nn.Module, enabled: bool, scale: float = 1.0) -> None:
    """Enable or disable all LoRA adapters on the model."""
    for m in model.modules():
        if isinstance(m, LoRAConv2d):
            m.enabled = enabled
            m.lora_scale = scale


def save_lora(model: nn.Module, path: Path, name: str = "ultra-color", rank: int = 8, alpha: float = 16.0, meta: dict | None = None) -> None:
    state = {}
    for mod_name, m in model.named_modules():
        if isinstance(m, LoRAConv2d):
            state[f"{mod_name}.lora_a.weight"] = m.lora_a.weight.detach().cpu().half()
            state[f"{mod_name}.lora_b.weight"] = m.lora_b.weight.detach().cpu().half()
    payload = {
        "lora_name": name,
        "rank": rank,
        "alpha": alpha,
        "state_dict": state,
        **(meta or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_lora(model: nn.Module, path: Path, enabled: bool = True, scale: float = 1.0) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    rank = int(ck.get("rank", 8))
    alpha = float(ck.get("alpha", 16.0))
    device = next(model.parameters()).device
    # Inject LoRA wrappers if not already injected
    has_lora = any(isinstance(m, LoRAConv2d) for m in model.modules())
    if not has_lora:
        inject_lora(model, rank=rank, alpha=alpha)
        model.to(device)
    state = ck["state_dict"]
    for mod_name, m in model.named_modules():
        if isinstance(m, LoRAConv2d):
            m.lora_a.weight.data.copy_(state[f"{mod_name}.lora_a.weight"].float().to(device))
            m.lora_b.weight.data.copy_(state[f"{mod_name}.lora_b.weight"].float().to(device))
    set_lora_enabled(model, enabled=enabled, scale=scale)
    return ck
