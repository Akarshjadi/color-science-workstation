"""Strength blending: subtle / balanced / strong variants."""
import numpy as np

def blend_strength(source_linear: np.ndarray, 
                   transferred_linear: np.ndarray,
                   strength: float) -> np.ndarray:
    """Blend between source and transferred by strength.
    
    strength=0: source only. strength=1: fully transferred.
    """
    out = (1 - strength) * source_linear + strength * transferred_linear
    return np.clip(out, 0.0, 1.0)
