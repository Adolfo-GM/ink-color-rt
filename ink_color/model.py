"""InkColor: Compact arbitrary-size greyscale-to-color network based on Ink-1."""
import torch
from torch import nn
import torch.nn.functional as F


def conv(a: int, b: int, k: int = 3) -> nn.Conv2d:
    return nn.Conv2d(a, b, k, padding=k // 2)


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB in [0, 1] (B,3,H,W) to YCbCr with Y in [0,1], Cb/Cr in [-0.5,0.5]."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    """Convert YCbCr (Y in [0,1], Cb/Cr in [-0.5,0.5]) to RGB in [0,1]."""
    y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2], ycbcr[:, 2:3]
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def rgb_to_luma(rgb: torch.Tensor) -> torch.Tensor:
    """Extract 1-channel BT.601 luminance Y in [0, 1] from RGB (B,3,H,W)."""
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


class Detail(nn.Module):
    """Residual detail block from Ink-1."""

    def __init__(self, c: int):
        super().__init__()
        self.map = nn.Sequential(conv(c, c), nn.LeakyReLU(0.12), conv(c, c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.map(x) * 0.25


class InkColor(nn.Module):
    """
    Greyscale-to-color model based on Ink-1 (~705K parameters, ~1.4 MB FP16).

    Takes 1-channel luminance Y in [0, 1] of ANY height, width, and aspect ratio,
    predicts 2-channel chroma (Cb, Cr) in [-0.5, 0.5], and reconstructs full RGB
    while preserving input luminance detail.
    """

    def __init__(self, c: int = 64, depth: int = 8, ctx_c: int = 56, fine_c: int = 32):
        super().__init__()
        self.config = dict(c=c, depth=depth, ctx_c=ctx_c, fine_c=fine_c)
        self.input = conv(1, c)
        self.groups = nn.ModuleList(
            nn.Sequential(Detail(c), Detail(c)) for _ in range(depth // 2)
        )
        self.fuse = conv(c * (depth // 2), c, 1)

        # Multi-scale + global context branch (works for any H, W including odd sizes)
        self.ctx_in = conv(c, ctx_c, 1)
        self.ctx_block = Detail(ctx_c)
        self.global_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ctx_c, ctx_c, 1),
            nn.LeakyReLU(0.12),
        )
        self.bridge = nn.Sequential(
            conv(c + ctx_c, fine_c, 3),
            nn.LeakyReLU(0.12),
        )
        self.fine = Detail(fine_c)
        self.head = conv(fine_c, 2, 3)

        with torch.no_grad():
            self.head.weight.mul_(0.03)
            self.head.bias.zero_()

    def forward_chroma(self, luma: torch.Tensor) -> torch.Tensor:
        """Predict (Cb, Cr) in [-0.5, 0.5] from 1-channel luminance in [0, 1]."""
        h, w = luma.shape[-2:]
        h0 = self.input(luma - 0.5)
        x = h0
        stages = []
        for group in self.groups:
            x = group(x)
            stages.append(x)
        fused = self.fuse(torch.cat(stages, dim=1)) + h0

        # Quarter-resolution context + global scene context
        ch = max(1, h // 4)
        cw = max(1, w // 4)
        ctx = F.interpolate(self.ctx_in(fused), size=(ch, cw), mode="bilinear", align_corners=False)
        ctx = self.ctx_block(ctx)
        ctx = ctx + self.global_proj(ctx)
        ctx = F.interpolate(ctx, size=(h, w), mode="bilinear", align_corners=False)

        z = self.fine(self.bridge(torch.cat([fused, ctx], dim=1)))
        chroma = torch.tanh(self.head(z)) * 0.5
        return chroma

    def forward(self, luma: torch.Tensor) -> torch.Tensor:
        """Colorize 1-channel luminance (B,1,H,W) -> RGB (B,3,H,W) in [0, 1]."""
        chroma = self.forward_chroma(luma)
        return ycbcr_to_rgb(torch.cat([luma, chroma], dim=1))
