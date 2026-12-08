"""Diagnostics: histograms, clipping stats, gamut violations."""
import numpy as np

def clipping_stats(rgb: np.ndarray) -> dict:
    """Return clipping statistics for linear RGB."""
    out_of_range = (rgb < 0.0) | (rgb > 1.0)
    n_pixels = rgb.shape[0] * rgb.shape[1] if rgb.ndim == 3 else rgb.size // 3
    return {
        "out_of_range_fraction": float(out_of_range.any(axis=-1).mean()),
        "min_value": float(rgb.min()),
        "max_value": float(rgb.max()),
    }

def gamut_violation_stats(rgb_linear: np.ndarray) -> dict:
    """Fraction of pixels outside [0,1] gamut."""
    violations = ~np.all((rgb_linear >= 0.0) & (rgb_linear <= 1.0), axis=-1)
    return {
        "violation_fraction": float(violations.mean()),
        "n_violating": int(violations.sum()),
    }

def histogram_luminance(rgb_linear: np.ndarray, n_bins: int = 256) -> np.ndarray:
    """Luminance histogram (Rec.709 luma weights)."""
    luma = 0.2126 * rgb_linear[..., 0] + 0.7152 * rgb_linear[..., 1] + 0.0722 * rgb_linear[..., 2]
    hist, _ = np.histogram(luma.ravel(), bins=n_bins, range=(0.0, 1.0))
    return hist

def histogram_rgb(rgb: np.ndarray, n_bins: int = 256) -> np.ndarray:
    """Per-channel RGB histogram."""
    hists = []
    for c in range(3):
        hist, _ = np.histogram(rgb[..., c].ravel(), bins=n_bins, range=(0.0, 1.0))
        hists.append(hist)
    return np.stack(hists, axis=0)
