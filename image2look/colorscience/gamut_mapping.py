"""Perceptual gamut mapping: reduce OKLab chroma while preserving L and hue."""
import numpy as np

def gamut_compress_oklab(oklab: np.ndarray, 
                         max_chroma: float = 0.4,
                         method: str = "chroma_scale") -> np.ndarray:
    """Compress out-of-gamut colours by reducing chroma in OKLab space.
    
    oklab: (..., 3) array with L, a, b channels.
    max_chroma: upper bound on chroma magnitude (hypot(a, b)).
    method: "chroma_scale" scales a, b proportionally to keep hue.
    
    Returns: (..., 3) array with compressed chroma.
    """
    L, a, b = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    chroma = np.hypot(a, b)
    scale = np.where(chroma > max_chroma, max_chroma / np.maximum(chroma, 1e-7), 1.0)
    return np.stack([L, a * scale, b * scale], axis=-1)

def in_gamut_linear_rgb(rgb_linear: np.ndarray) -> np.ndarray:
    """Boolean mask: True where all channels in [0, 1]."""
    return np.all((rgb_linear >= 0.0) & (rgb_linear <= 1.0), axis=-1)
