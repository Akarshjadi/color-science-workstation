"""hdr_wheels.py — HDR Color Wheels (6 luma zones: Black..Specular).

Smoothstep luma zone masks in linear light, each with an (x,y) wheel offset
and exposure, parameterized by a global zone range + falloff. Applied after
the primary wheels (as Resolve's HDR Wheels sit in the chain).
"""
import torch
import torch.nn as nn


class HDRWheelsNode(nn.Module):
    """6-zone HDR wheels.

    zones: (6,3) wheel offsets (r,g,b) applied to each luma band.
    zexp:  (6,) exposure offset per zone (stops, applied multiplicatively in
           linear via 2**exp).
    range_: fraction of luma span the zones occupy (0.5 = middle half).
    falloff: smoothstep sharpness (0.5 = standard).
    """

    def forward(self, rgb, zones, zexp, range_=0.5, falloff=0.5):
        x = rgb
        luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        # 6 zone centers across the luma range [range_low, range_high]
        lo = (1.0 - range_) / 2.0
        hi = 1.0 - lo
        edges = torch.linspace(lo, hi, 7, device=x.device, dtype=x.dtype)
        for i in range(6):
            a, b = edges[i], edges[i + 1]
            # smoothstep band mask: 1 inside [a,b] center, 0 outside, falloff width
            band_w = (hi - lo) / 6.0
            smooth = falloff * band_w + 1e-6
            left = torch.clamp((luma - (a - smooth)) / smooth, 0.0, 1.0)
            right = torch.clamp(((b + smooth) - luma) / smooth, 0.0, 1.0)
            mask = torch.pow(torch.pow(left, 3.0) * torch.pow(1.0 - right, 3.0), 2.0)  # smoothstep^2
            mask = mask.unsqueeze(-1)
            off = zones[i]  # (3,)
            x = x + mask * off
            e = zexp[i]
            x = x * torch.pow(2.0, e)
        return torch.clamp(x, 0.0, 1.0)
