"""Train Ink-Color (greyscale-to-color) on all images in Models/Data with rich augmentation."""
import argparse
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ink_color.model import InkColor, rgb_to_ycbcr, ycbcr_to_rgb


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "Data"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_images(data_dir: Path) -> list[tuple[str, torch.Tensor]]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images found in {data_dir}")
    images: list[tuple[str, torch.Tensor]] = []
    for p in paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # (3, H, W) uint8
            images.append((p.name, t))
    return images


def augment_patch(img_u8: torch.Tensor, patch: int, device: torch.device) -> torch.Tensor:
    """
    Create an augmented RGB patch (3, patch, patch) in [0, 1] from a full image.
    Supports arbitrary aspect ratios, multi-scale crops, 90-deg + small-angle rotations,
    flips, and mild luminance/contrast jitter.
    """
    _, h, w = img_u8.shape
    x = img_u8.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)  # (1,3,H,W)

    # 1. Multi-scale random crop (from 30% to 100% of shorter/longer side, varied aspect ratio)
    if random.random() < 0.25:
        # Full-image view resized to patch (teaches global layout & full-frame color)
        crop = F.interpolate(x, size=(patch, patch), mode="bilinear", align_corners=False)
    else:
        scale = random.uniform(0.30, 1.0)
        aspect = random.uniform(0.75, 1.33)
        ch = max(32, min(h, int(round(min(h, w) * scale * math.sqrt(aspect)))))
        cw = max(32, min(w, int(round(min(h, w) * scale / math.sqrt(aspect)))))
        top = random.randint(0, max(0, h - ch))
        left = random.randint(0, max(0, w - cw))
        crop = x[:, :, top : top + ch, left : left + cw]
        crop = F.interpolate(crop, size=(patch, patch), mode="bilinear", align_corners=False)

    # 2. Random horizontal & vertical flips
    if random.random() < 0.5:
        crop = torch.flip(crop, dims=[3])
    if random.random() < 0.25:
        crop = torch.flip(crop, dims=[2])

    # 3. Random 90-degree rotations
    k = random.randint(0, 3)
    if k:
        crop = torch.rot90(crop, k=k, dims=[2, 3])

    # 4. Random small-angle affine rotation (-20 to +20 deg) with reflection padding
    if random.random() < 0.5:
        angle = math.radians(random.uniform(-20.0, 20.0))
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        theta = torch.tensor(
            [[[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]]],
            device=device,
            dtype=torch.float32,
        )
        grid = F.affine_grid(theta, crop.size(), align_corners=False)
        crop = F.grid_sample(crop, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # 5. Mild exposure/contrast/gamma jitter (preserves hue relationships while varying luma)
    if random.random() < 0.6:
        gamma = random.uniform(0.88, 1.14)
        gain = random.uniform(0.92, 1.08)
        bias = random.uniform(-0.03, 0.03)
        crop = (crop.clamp(1e-5, 1.0).pow(gamma) * gain + bias).clamp(0.0, 1.0)

    return crop.squeeze(0)


def grad_l1(delta: torch.Tensor) -> torch.Tensor:
    dx = delta[:, :, :, 1:] - delta[:, :, :, :-1]
    dy = delta[:, :, 1:, :] - delta[:, :, :-1, :]
    return 0.5 * (dx.abs().mean() + dy.abs().mean())


@torch.no_grad()
def save_preview_grid(
    model: InkColor,
    images: list[tuple[str, torch.Tensor]],
    out_path: Path,
    device: torch.device,
    max_items: int = 6,
    thumb_h: int = 256,
) -> None:
    model.eval()
    rows = []
    step_idx = max(1, len(images) // max_items)
    selected = images[::step_idx][:max_items]
    for _, img_u8 in selected:
        rgb = img_u8.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
        _, _, h, w = rgb.shape
        new_w = max(32, int(round(w * (thumb_h / h))))
        rgb_r = F.interpolate(rgb, size=(thumb_h, new_w), mode="bilinear", align_corners=False)
        y = rgb_to_ycbcr(rgb_r)[:, 0:1]
        pred = model(y).clamp(0.0, 1.0)
        gray3 = y.repeat(1, 3, 1, 1)
        strip = torch.cat([gray3, pred, rgb_r], dim=3).squeeze(0)  # (3, H, 3*W)
        rows.append(strip.cpu())

    max_w = max(r.shape[2] for r in rows)
    canvas = torch.zeros((3, thumb_h * len(rows), max_w), dtype=torch.float32)
    for i, r in enumerate(rows):
        canvas[:, i * thumb_h : (i + 1) * thumb_h, : r.shape[2]] = r

    arr = (canvas.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(out_path)


def export_fp16(ema: InkColor, out_path: Path, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_fp16 = {k: v.detach().cpu().half() for k, v in ema.state_dict().items()}
    payload = {
        "arch": "InkColor",
        "config": ema.config,
        "state_dict": state_fp16,
        **meta,
    }
    torch.save(payload, out_path)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    images = load_images(Path(args.data))
    print(f"Loaded {len(images)} training images from {args.data}")

    net = InkColor().to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"InkColor parameters: {n_params:,} (~{n_params * 2 / 1e6:.2f} MB in FP16)")

    ema = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    out_dir = ROOT / "checkpoints"
    weights_dir = ROOT / "weights"
    preview_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    use_amp = device.type == "cuda"
    best_psnr = -1.0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        net.train()
        # Cosine LR with short warmup
        if step <= 50:
            lr = args.lr * (step / 50.0)
        else:
            prog = (step - 50) / max(1, args.steps - 50)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch_list = [
            augment_patch(images[random.randrange(len(images))][1], args.patch, device)
            for _ in range(args.batch)
        ]
        rgb = torch.stack(batch_list, dim=0)
        ycbcr = rgb_to_ycbcr(rgb)
        luma = ycbcr[:, 0:1]
        target_chroma = ycbcr[:, 1:3]

        # Weight saturated pixels slightly higher so colors don't wash out to grey/sepia
        sat_weight = 1.0 + 2.5 * target_chroma.abs().sum(dim=1, keepdim=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_chroma = net.forward_chroma(luma)
            pred_rgb = ycbcr_to_rgb(torch.cat([luma, pred_chroma], dim=1))
            chroma_delta = pred_chroma - target_chroma
            l1_chroma = (chroma_delta.abs() * sat_weight).mean()
            l1_rgb = (pred_rgb - rgb).abs().mean()
            edge_chroma = grad_l1(chroma_delta)
            loss = l1_chroma + 0.5 * l1_rgb + 0.25 * edge_chroma

        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        # EMA update
        ema_decay = min(0.995, 1.0 - 1.0 / (step + 10))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), net.parameters()):
                p_ema.lerp_(p, 1.0 - ema_decay)

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            # Evaluate on all 46 images at native aspect ratio (max side 512 for speed)
            ema.eval()
            psnrs = []
            maes = []
            with torch.no_grad():
                for _, img_u8 in images:
                    full = img_u8.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
                    _, _, h, w = full.shape
                    scale = min(1.0, 512.0 / max(h, w))
                    if scale < 1.0:
                        full = F.interpolate(
                            full,
                            size=(max(16, int(round(h * scale))), max(16, int(round(w * scale)))),
                            mode="bilinear",
                            align_corners=False,
                        )
                    y = rgb_to_ycbcr(full)[:, 0:1]
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        pred = ema(y)
                    pred = pred.float().clamp(0.0, 1.0)
                    mse = (pred - full).square().mean().clamp_min(1e-10)
                    psnrs.append(float(-10.0 * torch.log10(mse)))
                    maes.append(float((pred - full).abs().mean()))

            mean_psnr = float(np.mean(psnrs))
            mean_mae = float(np.mean(maes))
            elapsed = time.time() - t0
            rec = dict(
                step=step,
                loss=round(float(loss.item()), 5),
                psnr=round(mean_psnr, 3),
                mae=round(mean_mae, 5),
                lr=round(lr, 7),
                elapsed_s=round(elapsed, 1),
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"step {step:4d}/{args.steps} | loss={rec['loss']:.4f} | "
                f"PSNR={rec['psnr']:.2f} dB | MAE={rec['mae']:.4f} | "
                f"lr={lr:.2e} | {elapsed:.1f}s"
            )

            if mean_psnr > best_psnr:
                best_psnr = mean_psnr
                export_fp16(
                    ema,
                    weights_dir / "ink-color-best.pt",
                    meta=dict(step=step, psnr=round(best_psnr, 4), params=n_params),
                )

            if step % (args.log_every * 2) == 0 or step == args.steps:
                save_preview_grid(ema, images, preview_dir / f"preview_step_{step:04d}.png", device)

    torch.save(
        dict(
            net=net.state_dict(),
            ema=ema.state_dict(),
            optimizer=opt.state_dict(),
            step=args.steps,
            best_psnr=best_psnr,
            config=net.config,
        ),
        out_dir / "last.pt",
    )
    export_fp16(
        ema,
        weights_dir / "ink-color-last.pt",
        meta=dict(step=args.steps, psnr=round(best_psnr, 4), params=n_params),
    )
    print(f"Done in {time.time() - t0:.1f}s! Best PSNR: {best_psnr:.2f} dB")
    print(f"Best weights saved to: {weights_dir / 'ink-color-best.pt'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train Ink-Color greyscale-to-color model")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Directory with training images")
    p.add_argument("--steps", type=int, default=1200, help="Total training steps")
    p.add_argument("--batch", type=int, default=16, help="Batch size")
    p.add_argument("--patch", type=int, default=256, help="Training crop size")
    p.add_argument("--lr", type=float, default=6e-4, help="Peak learning rate")
    p.add_argument("--log-every", type=int, default=100, help="Eval/log interval in steps")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--cpu", action="store_true", help="Force CPU training")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
