"""Hue sector extraction with smooth circular membership."""
import torch
import numpy as np
from dataclasses import dataclass

SECTOR_NAMES = ["red", "yellow", "green", "cyan", "blue", "magenta"]
SECTOR_CENTERS = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]  # degrees

@dataclass
class HueSectors:
    masks: list[torch.Tensor]  # 6 x (H, W) soft masks
    names: list[str]

def extract_hue_sectors(hue: torch.Tensor, 
                         chroma: torch.Tensor,
                         sigma_deg: float = 40.0) -> HueSectors:
    """Six-sector circular hue membership.
    
    hue: (H, W) in [0, 360) degrees.
    chroma: (H, W) in [0, 1] — used to downweight low-chroma pixels.
    sigma_deg: Gaussian width in degrees.
    
    Returns soft masks: (H, W) each, summing to ~1 across sectors per pixel.
    """
    masks = []
    for center in SECTOR_CENTERS:
        # Angular distance (circular)
        diff = (hue - center) % 360.0
        diff = torch.minimum(diff, 360.0 - diff)
        # Gaussian membership
        mask = torch.exp(-0.5 * (diff / sigma_deg) ** 2)
        # Downweight low-chroma pixels
        mask = mask * torch.clamp(chroma * 3.0, 0.0, 1.0)
        masks.append(mask)
    
    # Normalize so they sum to 1
    total = sum(masks) + 1e-8
    masks = [m / total for m in masks]
    
    return HueSectors(masks=masks, names=SECTOR_NAMES)
