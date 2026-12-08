"""Skin detection: soft probability mask with confidence."""
import torch
import numpy as np
from dataclasses import dataclass

@dataclass
class SkinInfo:
    mask: torch.Tensor       # (H, W) soft skin probability
    confidence: float        # 0-1
    n_samples: int

def detect_skin(rgb: torch.Tensor) -> SkinInfo:
    """Soft skin probability from HSV features.
    
    Uses a combination of:
    - R > G > B ordering (skin-tone bias)
    - Hue in [0, 50] degrees (warm range)
    - Chroma in [0.05, 0.5] range
    
    This is a heuristic — confidence reflects sample density.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    
    # Convert to HSV
    max_c = torch.max(r, torch.max(g, b))
    min_c = torch.min(r, torch.min(g, b))
    chroma = max_c - min_c
    value = max_c
    
    # Hue (degrees) — vectorized torch.where approach
    with torch.no_grad():
        safe_chroma = torch.where(chroma > 1e-7, chroma, torch.ones_like(chroma))
        h_r = ((g - b) / safe_chroma) % 6.0
        h_g = ((b - r) / safe_chroma + 2.0) % 6.0
        h_b = ((r - g) / safe_chroma + 4.0) % 6.0
        hue = torch.where(max_c == r, h_r, torch.where(max_c == g, h_g, h_b)) * 60.0
        hue = hue % 360.0
    
    # Skin hue: roughly 0-50 degrees (or 330-360)
    hue_in_range = ((hue >= 0.0) & (hue <= 50.0)) | ((hue >= 330.0) & (hue <= 360.0))
    chroma_in_range = (chroma > 0.05) & (chroma < 0.5)
    order_score = (r > g) * 0.5 + (g > b) * 0.3
    
    skin_prob = (hue_in_range.float() * 0.4 + 
                 chroma_in_range.float() * 0.3 + 
                 order_score * 0.3)
    skin_prob = torch.clamp(skin_prob, 0.0, 1.0)
    
    n_samples = int((skin_prob > 0.3).sum().item())
    confidence = min(1.0, n_samples / max(skin_prob.numel() * 0.05, 1.0))
    
    return SkinInfo(mask=skin_prob, confidence=confidence, n_samples=n_samples)
