"""PASS A — Analytical initialization of grading parameters."""
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class PassAResult:
    params: dict          # Initial parameter values
    active_mask: dict    # Which parameter groups are active
    confidence: dict     # Per-group confidence
    warnings: list = field(default_factory=list)

def run_pass_a(source_luma,
               source_chroma,
               source_hue,
               ref_luma,
               ref_chroma,
               ref_hue,
               source_neutral_conf: float = 0.5,
               ref_neutral_conf: float = 0.5) -> PassAResult:
    """Estimate initial grading parameters from tonal/chromatic statistics.
    
    source_luma, ref_luma: torch.Tensor (H, W) in [0,1]
    source_chroma, ref_chroma: torch.Tensor (H, W, 3) linear RGB
    """
    warnings = []
    
    # --- Exposure: compare median luminance ---
    s_luma_med = float(source_luma.median())
    r_luma_med = float(ref_luma.median())
    
    # Exposure in stops (log2)
    if s_luma_med > 0.01:
        exposure_stops = float(np.clip(np.log2(max(r_luma_med, 0.01) / s_luma_med), -2.0, 2.0))
    else:
        exposure_stops = 0.0
        warnings.append("Source luminance too low for reliable exposure estimate")
    
    # --- Contrast: compare luminance spread (IQR) ---
    s_iqr = float(source_luma.quantile(0.75) - source_luma.quantile(0.25))
    r_iqr = float(ref_luma.quantile(0.75) - ref_luma.quantile(0.25))
    
    if s_iqr > 0.01:
        contrast = float(np.clip(r_iqr / s_iqr, 0.2, 2.0))
    else:
        contrast = 1.0
        warnings.append("Source IQR too small for contrast estimate")
    
    # --- Pivot: use 50th percentile of source luminance ---
    pivot = float(np.clip(float(source_luma.median()), 0.0, 1.0))
    
    # --- Temperature / Tint: from chromaticity ---
    temp_shift = 0.0
    tint_shift = 0.0
    
    if source_neutral_conf > 0.4:
        s_chroma_r = float(source_chroma[..., 0].mean())
        s_chroma_b = float(source_chroma[..., 2].mean())
        r_chroma_r = float(ref_chroma[..., 0].mean())
        r_chroma_b = float(ref_chroma[..., 2].mean())
        temp_shift = float(np.clip((r_chroma_r - r_chroma_b - s_chroma_r + s_chroma_b) * 2.0, -1.0, 1.0))
    else:
        warnings.append("Neutral confidence too low for white balance estimate")
    
    # --- Saturation: compare mean chroma ---
    s_chroma_mean = float(source_chroma.mean()) if source_chroma.numel() > 0 else 0.0
    r_chroma_mean = float(ref_chroma.mean()) if ref_chroma.numel() > 0 else 0.0
    saturation = float(np.clip(r_chroma_mean / max(s_chroma_mean, 0.01), 0.0, 2.0))
    
    params = {
        "exposure_stops": exposure_stops,
        "contrast": contrast,
        "pivot": pivot,
        "temp_shift_normalized": temp_shift,
        "tint_shift_normalized": tint_shift,
        "saturation_multiplier": saturation,
    }
    
    active_mask = {
        "primaries": True,
        "color_wheels": s_chroma_mean > 0.02,
        "luma_curve": abs(contrast - 1.0) > 0.05,
        "six_vector": r_chroma_mean > 0.05,
        "skin_protection": False,
    }
    
    confidence = {
        "primaries": 0.6 if s_luma_med > 0.05 else 0.3,
        "color_wheels": min(1.0, s_chroma_mean * 10),
        "luma_curve": min(1.0, s_iqr * 3),
        "six_vector": min(1.0, r_chroma_mean * 8),
        "skin_protection": 0.0,
    }
    
    return PassAResult(params=params, active_mask=active_mask, confidence=confidence, warnings=warnings)
