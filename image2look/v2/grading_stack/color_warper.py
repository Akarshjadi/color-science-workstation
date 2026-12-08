"""color_warper.py — Color Warper (bilinear hue-saturation grid interpolation).

Re-maps (H,S) to new (H,S) via a 6-sector hue x [low,high]-saturation lattice
of control points, differentiable. Uses the shared HSV util.
"""
import torch
import torch.nn as nn
from .hsv_util import rgb_to_hsv, hsv_to_rgb


class ColorWarperNode(nn.Module):
    """Bilinear warper over a 6-sector hue x 2-row sat grid.

    dh: (6,2) hue deltas (deg) at [low-sat, high-sat] for each sector.
    ds: (6,2) saturation multipliers at the two sat rows.
    """

    def forward(self, rgb, dh, ds):
        h, s, v = rgb_to_hsv(rgb)
        sec = torch.clamp((h / 60.0).long(), 0, 5)
        frac = (h / 60.0 - sec.float())          # 0..1 within sector
        srow = torch.clamp(s.long(), 0, 1)        # two sat rows
        i = sec
        j = (sec + 1) % 6
        w = frac
        dh_out = w * dh[i, srow] + (1.0 - w) * dh[j, srow]
        ds_out = w * ds[i, srow] + (1.0 - w) * ds[j, srow]
        h_new = (h + dh_out) % 360.0
        s_new = torch.clamp(s * ds_out, 0.0, 1.0)
        return torch.clamp(hsv_to_rgb(h_new, s_new, v), 0.0, 1.0)
