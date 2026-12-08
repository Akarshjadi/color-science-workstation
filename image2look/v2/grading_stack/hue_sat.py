"""NODE 04 — Hue/Sat: Six-vector HSL + Skin protection."""
import torch
import torch.nn as nn

class HueSatNode(nn.Module):
    """Differentiable six-sector HSL node.
    
    Each sector (red, yellow, green, cyan, blue, magenta) has:
    - hue_shift_deg: [-30, +30]
    - sat_multiplier: [0.0, 2.0] (1.0 = neutral)
    - lum_delta: [-0.2, +0.2]
    
    Skin protection:
    - skin_hue_shift_deg: [-15, +15]
    - skin_sat_delta: [-0.5, +0.5]
    - protection_strength: [0.0, 1.0]
    """
    
    NEUTRAL = {
        "six_vector_hue": [0.0]*6,
        "six_vector_sat": [1.0]*6,
        "six_vector_lum": [0.0]*6,
        "skin_hue_shift_deg": 0.0,
        "skin_sat_delta": 0.0,
        "protection_strength": 0.0,
    }
    
    def __init__(self):
        super().__init__()
    
    def _rgb_to_hsv(self, rgb: torch.Tensor) -> tuple:
        """Differentiable-ish RGB to HSV. Returns H(0-360), S(0-1), V(0-1)."""
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        max_c = torch.max(r, torch.max(g, b))
        min_c = torch.min(r, torch.min(g, b))
        chroma = max_c - min_c
        
        # Hue
        hue = torch.zeros_like(max_c)
        mask = (chroma > 1e-7) & (max_c == r)
        hue = torch.where(mask, ((g - b) / torch.clamp(chroma, 1e-7) % 6) * 60, hue)
        mask = (chroma > 1e-7) & (max_c == g) & ~mask
        hue = torch.where(mask, ((b - r) / torch.clamp(chroma, 1e-7) + 2) * 60, hue)
        mask = (chroma > 1e-7) & (max_c == b) & ~(mask | (chroma > 1e-7))
        hue = torch.where(mask, ((r - g) / torch.clamp(chroma, 1e-7) + 4) * 60, hue)
        hue = hue % 360.0
        
        sat = torch.where(max_c > 1e-7, chroma / max_c, torch.zeros_like(max_c))
        
        return hue, sat, max_c
    
    def _hsv_to_rgb(self, h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """HSV to RGB (differentiable through PyTorch ops)."""
        h = torch.clamp(h, 0.0, 359.999)
        c = v * s
        x = c * (1.0 - torch.abs((h / 60.0) % 2.0 - 1.0))
        m = v - c
        
        r, g, b = torch.zeros_like(c), torch.zeros_like(c), torch.zeros_like(c)
        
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
    
    def forward(self, rgb: torch.Tensor,
                skin_mask: torch.Tensor,
                six_hue: torch.Tensor,
                six_sat: torch.Tensor,
                six_lum: torch.Tensor,
                skin_hue: torch.Tensor,
                skin_sat: torch.Tensor,
                protection: torch.Tensor) -> torch.Tensor:
        """Apply HSL adjustments.
        
        rgb: (..., 3) linear [0,1].
        skin_mask: (...,) soft skin probability [0,1].
        six_*: tensors of shape (6,).
        """
        out = rgb
        
        h, s, v = self._rgb_to_hsv(out)
        
        # Apply six-sector shifts (simplified: use hue to pick sector weight)
        # For each sector, weight by circular proximity
        sector_centers = [0, 60, 120, 180, 240, 300]
        for i, center in enumerate(sector_centers):
            diff = (h - center) % 360
            diff = torch.minimum(diff, 360 - diff)
            weight = torch.exp(-0.5 * (diff / 30.0) ** 2)
            weight = weight * (s > 0.05).float()  # Only apply to chromatic pixels
            
            h = h + six_hue[i] * weight
            s = s * six_sat[i] ** weight
            v = v + six_lum[i] * weight
        
        h = h % 360.0
        s = torch.clamp(s, 0.0, 1.0)
        v = torch.clamp(v, 0.0, 1.0)
        
        # Skin protection
        if protection > 0:
            h = h + skin_hue * skin_mask * protection
            s = s + skin_sat * skin_mask * protection
        
        out = self._hsv_to_rgb(h, s, v)
        return torch.clamp(out, 0.0, 1.0)
