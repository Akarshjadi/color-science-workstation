"""Neutral region detection."""
import torch
import numpy as np
from dataclasses import dataclass

@dataclass
class NeutralInfo:
    mask: torch.Tensor       # (H, W) soft neutral mask
    confidence: float        # 0-1
    mean_chroma: float
    n_samples: int

def detect_neutrals(hue: torch.Tensor, chroma: torch.Tensor,
                     chroma_threshold: float = 0.05) -> NeutralInfo:
    """Identify likely neutral pixels (low chroma).
    
    Uses soft mask: pixels with chroma below threshold get higher weight.
    """
    soft_mask = torch.sigmoid((chroma_threshold - chroma) * 20.0)
    
    n_pixels = soft_mask.sum().item()
    confidence = min(1.0, n_pixels / max(soft_mask.numel() * 0.01, 1.0))
    mean_chroma = (chroma * soft_mask).sum().item() / max(n_pixels, 1.0)
    
    return NeutralInfo(
        mask=soft_mask,
        confidence=confidence,
        mean_chroma=mean_chroma,
        n_samples=int(n_pixels),
    )
