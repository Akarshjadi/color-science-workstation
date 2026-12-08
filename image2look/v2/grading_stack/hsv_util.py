"""Shared differentiable HSV helpers (H in degrees 0-360), reused by
color_slice / color_warper. Mirrors the proven HueSatNode logic."""
import torch


def rgb_to_hsv(rgb: torch.Tensor):
    """Differentiable RGB -> (H[0,360), S[0,1], V[0,1])."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_c = torch.max(r, torch.max(g, b))
    min_c = torch.min(r, torch.min(g, b))
    chroma = max_c - min_c
    hue = torch.zeros_like(max_c)
    m = chroma > 1e-7
    hue = torch.where(m & (max_c == r), ((g - b) / torch.clamp(chroma, 1e-7) % 6) * 60, hue)
    hue = torch.where(m & (max_c == g) & (max_c != r), ((b - r) / torch.clamp(chroma, 1e-7) + 2) * 60, hue)
    hue = torch.where(m & (max_c == b) & (max_c != g), ((r - g) / torch.clamp(chroma, 1e-7) + 4) * 60, hue)
    hue = hue % 360.0
    sat = torch.where(max_c > 1e-7, chroma / max_c, torch.zeros_like(max_c))
    return hue, sat, max_c


def hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Differentiable HSV (h deg) -> RGB."""
    h = torch.clamp(h, 0.0, 359.999)
    c = v * s
    x = c * (1.0 - torch.abs((h / 60.0) % 2.0 - 1.0))
    m = v - c
    r = g = b = torch.zeros_like(c)
    for lo, hi, hr, hg, hb in [
        (0, 60, c, x, 0), (60, 120, x, c, 0),
        (120, 180, 0, c, x), (180, 240, 0, x, c),
        (240, 300, x, 0, c), (300, 360, c, 0, x),
    ]:
        mask = (h >= lo) & (h < hi)
        r = torch.where(mask, hr + m, r)
        g = torch.where(mask, hg + m, g)
        b = torch.where(mask, hb + m, b)
    return torch.stack([r, g, b], dim=-1)
