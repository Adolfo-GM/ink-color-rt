"""
Ink-Color-RT: INT8 Quantization-Aware Fine-Tuning (QAT) of Ink-Color for Meta Quest 2.
Starts from Ink-Color FP16 weights, wraps all Conv2d layers with per-channel INT8 weight
and per-tensor INT8 activation fake-quantization (STE), fine-tunes on all 46 images in Models/Data,
and exports true INT8 weights (weights/ink-color-rt-int8.pt, ~735 KB) + compatible weights/ink-color-best.pt.
"""
import argparse
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ink_color.model import InkColor, rgb_to_ycbcr, ycbcr_to_rgb
from train import DEFAULT_DATA, augment_patch, grad_l1, load_images, seed_everything


ROOT = Path(__file__).resolve().parent
BASE_WEIGHTS = ROOT / "weights" / "ink-color-fp16-base.pt"


def fake_quant_per_channel_w(w: torch.Tensor) -> torch.Tensor:
    max_val = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    scale = max_val / 127.0
    q = (w / scale).round().clamp(-127.0, 127.0) * scale
    return w + (q - w).detach()


def fake_quant_per_tensor_a(x: torch.Tensor) -> torch.Tensor:
    max_val = x.detach().abs().amax().clamp_min(1e-8)
    scale = max_val / 127.0
    q = (x / scale).round().clamp(-127.0, 127.0) * scale
    return x + (q - x).detach()


class QATConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = nn.Parameter(conv.bias.detach().clone()) if conv.bias is not None else None
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            fake_quant_per_tensor_a(x),
            fake_quant_per_channel_w(self.weight),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def quantize_weight_int8(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weight.detach().cpu().float()
        max_val = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        scale = (max_val / 127.0).squeeze()
        q = (w / (max_val / 127.0)).round().clamp(-127, 127).to(torch.int8)
        return q, scale


def wrap_qat(module: nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
            count += 1
        else:
            count += wrap_qat(child)
    return count


@torch.no_grad()
def evaluate_all(model: nn.Module, images: list[tuple[str, torch.Tensor]], device: torch.device) -> float:
    model.eval()
    psnrs = []
    for _, img_u8 in images:
        full = img_u8.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
        _, _, h, w = full.shape
        s = min(1.0, 512.0 / max(h, w))
        if s < 1.0:
            full = F.interpolate(full, size=(max(16, int(round(h * s))), max(16, int(round(w * s)))), mode="bilinear", align_corners=False)
        y = rgb_to_ycbcr(full)[:, 0:1]
        pred = model(y).clamp(0.0, 1.0)
        mse = (pred - full).square().mean().clamp_min(1e-10)
        psnrs.append(float(-10.0 * torch.log10(mse)))
    return float(np.mean(psnrs))


def export_int8(model: nn.Module, out_path: Path, cfg: dict, step: int, psnr: float) -> None:
    int8_weights, scales, biases = {}, {}, {}
    for name, m in model.named_modules():
        if isinstance(m, QATConv2d):
            q, s = m.quantize_weight_int8()
            int8_weights[f"{name}.weight"] = q
            scales[f"{name}.scale"] = s
            if m.bias is not None:
                biases[f"{name}.bias"] = m.bias.detach().cpu().half()
    torch.save(
        dict(
            arch="InkColor",
            quantization="int8_per_channel_qat",
            config=cfg,
            step=step,
            psnr=round(psnr, 4),
            int8_weights=int8_weights,
            scales=scales,
            biases=biases,
        ),
        out_path,
    )


def export_dequantized(model: nn.Module, out_path: Path, cfg: dict, step: int, psnr: float) -> None:
    state = {}
    for name, m in model.named_modules():
        if isinstance(m, QATConv2d):
            q, s = m.quantize_weight_int8()
            state[f"{name}.weight"] = (q.float() * s.view(-1, 1, 1, 1)).half()
            if m.bias is not None:
                state[f"{name}.bias"] = m.bias.detach().cpu().half()
    torch.save(dict(arch="InkColor", config=cfg, step=step, psnr=round(psnr, 4), state_dict=state), out_path)


def train_qat(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    images = load_images(Path(args.data))
    print(f"Loaded {len(images)} images from {args.data}")

    ck = torch.load(Path(args.base), map_location="cpu", weights_only=True)
    cfg = ck.get("config", {})
    net = InkColor(**cfg)
    net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    net = net.to(device)

    n_wrapped = wrap_qat(net)
    net = net.to(device)
    print(f"Wrapped {n_wrapped} Conv2d layers with INT8 QAT")

    ptq_psnr = evaluate_all(net, images, device)
    print(f"Initial INT8 PTQ PSNR: {ptq_psnr:.3f} dB")

    ema = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    out_dir = ROOT / "checkpoints"
    weights_dir = ROOT / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    best = ptq_psnr
    t0 = time.time()

    for step in range(1, args.steps + 1):
        net.train()
        prog = step / max(1, args.steps)
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        rgb = torch.stack([augment_patch(images[random.randrange(len(images))][1], args.patch, device) for _ in range(args.batch)], dim=0)
        ycbcr = rgb_to_ycbcr(rgb)
        luma, target_c = ycbcr[:, 0:1], ycbcr[:, 1:3]
        sat_w = 1.0 + 2.5 * target_c.abs().sum(dim=1, keepdim=True)

        opt.zero_grad(set_to_none=True)
        pred_c = net.forward_chroma(luma)
        pred_rgb = ycbcr_to_rgb(torch.cat([luma, pred_c], dim=1))
        delta = pred_c - target_c
        loss = (delta.abs() * sat_w).mean() + 0.5 * (pred_rgb - rgb).abs().mean() + 0.25 * grad_l1(delta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        ema_decay = min(0.99, 1.0 - 1.0 / (step + 5))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1.0 - ema_decay)

        if step % 50 == 0 or step == args.steps:
            psnr = evaluate_all(ema, images, device)
            elapsed = time.time() - t0
            rec = dict(step=step, loss=round(float(loss.item()), 5), psnr=round(psnr, 4), elapsed_s=round(elapsed, 1))
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step:3d}/{args.steps} | loss={rec['loss']:.4f} | INT8 PSNR={psnr:.3f} dB | {elapsed:.1f}s")
            if psnr >= best:
                best = psnr
                export_int8(ema, weights_dir / "ink-color-rt-int8.pt", cfg, step, psnr)
                export_dequantized(ema, weights_dir / "ink-color-best.pt", cfg, step, psnr)

    int8_kb = (weights_dir / "ink-color-rt-int8.pt").stat().st_size / 1024.0
    print(f"Done in {time.time()-t0:.1f}s! PTQ={ptq_psnr:.3f} dB -> QAT INT8={best:.3f} dB | INT8 size: {int8_kb:.1f} KB")


def main() -> None:
    p = argparse.ArgumentParser(description="INT8 QAT fine-tuning for Ink-Color-RT")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_qat(args)


if __name__ == "__main__":
    main()
