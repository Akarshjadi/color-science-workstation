"""Tonal region extraction with smooth overlapping masks."""
import torch
import numpy as np
from dataclasses import dataclass

@dataclass
class TonalRegions:
    shadows: torch.Tensor      # (H, W) soft mask [0,1]
    midtones: torch.Tensor    # (H, W) soft mask [0,1]
    highlights: torch.Tensor  # (H, W) soft mask [0,1]

def extract_tonal_regions(luminance: torch.Tensor, 
                           shadow_end: float = 0.25,
                           mid_start: float = 0.25,
                           mid_end: float = 0.75,
                           highlight_start: float = 0.75,
                           overlap: float = 0.08) -> TonalRegions:
    """Smooth sigmoid-based tonal masks.
    
    luminance: (H, W) tensor in [0, 1].
    Returns overlapping soft masks (no hard boundaries).
    """
    # Smooth step function
    def smoothstep(x, edge0, edge1):
        t = torch.clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    
    # Shadows: high where x < shadow_end, tapering over overlap
    shadows = 1.0 - smoothstep(luminance, shadow_end - overlap, shadow_end + overlap)
    
    # Highlights: high where x > highlight_start
    highlights = smoothstep(luminance, highlight_start - overlap, highlight_start + overlap)
    
    # Midtones: 1 - shadows - highlights, clamped
    midtones = torch.clamp(1.0 - shadows - highlights, 0.0, 1.0)
    
    return TonalRegions(shadows=shadows, midtones=midtones, highlights=highlights)
