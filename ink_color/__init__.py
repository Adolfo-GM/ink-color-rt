"""Ink-Color: Compact greyscale-to-color model based on Ink-1."""
from .model import InkColor, rgb_to_ycbcr, ycbcr_to_rgb, rgb_to_luma

__all__ = ["InkColor", "rgb_to_ycbcr", "ycbcr_to_rgb", "rgb_to_luma"]
