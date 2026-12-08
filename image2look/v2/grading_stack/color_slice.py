"""color_slice.py — Subtractive Color Slice (6 hue sectors + 123deg Skin wedge).

Resolve's Color Slice is cylindrical: for each hue sector it applies
subtractive density (luma drops as chroma rises), saturation, and hue
rotation. Differentiable; uses the shared HSV util.
"""
import torch
import torch.nn as nn
from .hsv_util import rgb_to_hsv, hsv_to_rgb


class ColorSliceNode(nn.Module):
    """6-sector subtractive color slice + skin wedge.

    sector: (6,3) [density, sat, hue-deg] per sector.
    skin:   (3,) [density, sat, hue-deg] for the 123deg skin wedge.
    """

    def forward(self, rgb, sector, skin):
        h, s, v = rgb_to_hsv(rgb)
        out = rgb.clone()
        sec_idx = torch.clamp((h / 60.0).long(), 0, 5)
        for i in range(6):
            dens, sat, hue = float(sector[i][0]), float(sector[i][1]), float(sector[i][2])
            m = (sec_idx == i)
            if not m.any():
                continue
            s_new = torch.clamp(s * sat, 0.0, 1.0)
            # subtractive density: luma drops with chroma (deep rich colors)
            v_new = torch.clamp(v * (1.0 - dens * s), 0.0, 1.0)
            h_new = (h + hue) % 360.0
            sub = hsv_to_rgb(h_new, s_new, v_new)
            out = torch.where(m.unsqueeze(-1), sub, out)
        # skin wedge: pixels within 30deg of 123deg
        sdens, ssat, shue = float(skin[0]), float(skin[1]), float(skin[2])
        hd = torch.where(h > 180.0, h - 360.0, h)  # signed offset from 0
        skin_mask = torch.abs(hd - 123.0) < 30.0
        if skin_mask.any():
            s_new = torch.clamp(s * ssat, 0.0, 1.0)
            v_new = torch.clamp(v * (1.0 - sdens * s), 0.0, 1.0)
            h_new = (h + shue) % 360.0
            sub = hsv_to_rgb(h_new, s_new, v_new)
            out = torch.where(skin_mask.unsqueeze(-1), sub, out)
        return torch.clamp(out, 0.0, 1.0)
