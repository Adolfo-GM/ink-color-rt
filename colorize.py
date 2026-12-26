"""Colorize any greyscale (or RGB) image of arbitrary size and aspect ratio using Ink-Color."""
import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from ink_color.lora import load_lora
from ink_color.model import InkColor, rgb_to_luma


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "weights" / "ink-color-best.pt"
ULTRA_COLOR_LORA = ROOT / "weights" / "ultra-color-lora.pt"
EDGE_LORA = ROOT / "weights" / "edge-lora.pt"
EDGE_VIBRANT_LORA = ROOT / "weights" / "edge-vibrant-lora.pt"
SUPER_EDGE_VIBRANT_LORA = ROOT / "weights" / "super-edge-vibrant-lora.pt"
EDGE_RGB_LORA = ROOT / "weights" / "edge-rgb-lora.pt"
GAN_COLOR_LORA = ROOT / "weights" / "gan-color-lora.pt"
EDGE_COLORGUESSER_LORA = ROOT / "weights" / "edge-colorguesser-lora.pt"
EDGE_COLOR_CREATIVE_LORA = ROOT / "weights" / "edge-color-creative-lora.pt"


def load_model(
    weights_path: Path,
    device: torch.device,
    lora_path: Path | None = None,
    lora_enabled: bool = False,
    lora_scale: float = 1.0,
) -> InkColor:
    ck = torch.load(weights_path, map_location="cpu", weights_only=True)
    cfg = ck.get("config", {})
    model = InkColor(**cfg)
    state = {k: v.float() for k, v in ck["state_dict"].items()}
    model.load_state_dict(state)
    model = model.to(device).eval()
    if lora_path is not None:
        load_lora(model, lora_path, enabled=lora_enabled, scale=lora_scale)
    return model


@torch.no_grad()
def colorize_image(model: InkColor, im: Image.Image, device: torch.device) -> Image.Image:
    alpha = im.getchannel("A") if "A" in im.getbands() else None
    if im.mode == "L":
        arr = np.asarray(im, dtype=np.float32) / 255.0
        luma = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    else:
        rgb_im = im.convert("RGB")
        arr = np.asarray(rgb_im, dtype=np.float32) / 255.0
        rgb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        luma = rgb_to_luma(rgb)

    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        out = model(luma)
    out = out.float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_u8 = (out * 255.0).round().clip(0, 255).astype(np.uint8)
    res = Image.fromarray(out_u8, mode="RGB")
    if alpha is not None:
        res.putalpha(alpha)
    return res


def enlarge_with_ink2(image: Image.Image, script: Path, size: str, device: torch.device) -> Image.Image:
    """Run the separate Ink-2 release without importing its packages into this process."""
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "color.png"
        result = Path(tmp) / "enlarged.png"
        image.save(source)
        subprocess.run(
            [sys.executable, script, source, result, "--size", size, "--device", device.type],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with Image.open(result) as enlarged:
            return enlarged.copy()


def main() -> None:
    p = argparse.ArgumentParser(description="Colorize greyscale image(s) with Ink-Color")
    p.add_argument("input", type=str, help="Input image path")
    p.add_argument("output", type=str, help="Output PNG/JPG path")
    p.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="Path to base weights .pt")
    p.add_argument("--ultra-color", action="store_true", help="Enable the ultra-color LoRA")
    p.add_argument("--edge", action="store_true", help="Enable the -edge per-part color LoRA")
    p.add_argument("--edge-vibrant", action="store_true", help="Enable the edge-vibrant high-saturation per-part LoRA")
    p.add_argument("--super-edge-vibrant", action="store_true", help="Enable the super-edge-vibrant max-pop per-part LoRA")
    p.add_argument("--edge-rgb", action="store_true", help="Enable the edge-rgb full-spectrum anti-greyscale LoRA")
    p.add_argument("--gan-color", action="store_true", help="Enable the PatchGAN gan-color LoRA")
    p.add_argument("--edge-colorguesser", action="store_true", help="Enable the edge-colorguesser PatchGAN+hue-free LoRA")
    p.add_argument("--edge-color-creative", action="store_true", help="Enable the edge-color-creative 4-color palette LoRA")
    p.add_argument("--lora", type=str, default=None, help="Optional custom LoRA .pt path")
    p.add_argument("--lora-scale", type=float, default=1.0, help="LoRA strength multiplier (default 1.0)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--ink-2", choices=["2x", "4x"], help="Enlarge the colorized image with Ink-2")
    p.add_argument("--ink-2-dir", type=Path, help="Ink-2 directory containing upscale.py (default: ../ink-2 or ../ink-2-release)")
    args = p.parse_args()

    if args.ink_2:
        roots = [args.ink_2_dir] if args.ink_2_dir else [ROOT.parent / "ink-2", ROOT.parent / "ink-2-release"]
        script = next((root / "upscale.py" for root in roots if (root / "upscale.py").is_file()), None)
        if script is None:
            p.error("Ink-2 upscale.py was not found. Set --ink-2-dir to the Ink-2 release directory.")

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    )
    lora_path = (
        Path(args.lora)
        if args.lora
        else (
            EDGE_COLOR_CREATIVE_LORA
            if args.edge_color_creative
            else (
                EDGE_COLORGUESSER_LORA
                if args.edge_colorguesser
                else (
                    GAN_COLOR_LORA
                    if args.gan_color
                    else (
                        EDGE_RGB_LORA
                        if args.edge_rgb
                        else (
                            SUPER_EDGE_VIBRANT_LORA
                            if args.super_edge_vibrant
                            else (
                                EDGE_VIBRANT_LORA
                                if args.edge_vibrant
                                else (EDGE_LORA if args.edge else (ULTRA_COLOR_LORA if args.ultra_color else None))
                            )
                        )
                    )
                )
            )
        )
    )
    if lora_path is not None and not lora_path.is_file():
        p.error(f"Requested LoRA file not found: {lora_path}")
    model = load_model(
        Path(args.weights),
        device,
        lora_path=lora_path,
        lora_enabled=lora_path is not None,
        lora_scale=args.lora_scale,
    )
    with Image.open(args.input) as im:
        out = colorize_image(model, im, device)
    if args.ink_2:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            out = enlarge_with_ink2(out, script, args.ink_2, device)
        except subprocess.CalledProcessError as exc:
            p.error(f"Ink-2 failed with exit code {exc.returncode}")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    tag = f" [{lora_path.stem.removesuffix('-lora')} LoRA x{args.lora_scale}]" if lora_path else " [base]"
    if args.ink_2:
        tag += f" [Ink-2 {args.ink_2}]"
    print(f"Saved colorized image ({out.size[0]}x{out.size[1]}){tag} to {out_path}")


if __name__ == "__main__":
    main()
