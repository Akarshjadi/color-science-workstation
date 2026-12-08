"""Quality metrics: Delta E 2000, LUT fidelity, etc."""
import numpy as np
import colour

def delta_e_2000(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Compute Delta E 2000 between two RGB arrays.
    
    rgb1, rgb2: (H, W, 3) or (N, 3) float arrays in [0, 1] encoded sRGB/Rec.709.
    Returns: array of same spatial shape with Delta E values.
    """
    # Convert to Lab for Delta E
    lab1 = colour.convert(rgb1, 'sRGB', 'CIE Lab')
    lab2 = colour.convert(rgb2, 'sRGB', 'CIE Lab')
    return colour.delta_E(lab1, lab2, method='CIE 2000')

def delta_e_stats(rgb1: np.ndarray, rgb2: np.ndarray) -> dict:
    """Summary Delta E statistics."""
    de = delta_e_2000(rgb1, rgb2)
    return {
        "mean": float(de.mean()),
        "p50": float(np.percentile(de, 50)),
        "p95": float(np.percentile(de, 95)),
        "max": float(de.max()),
    }

def lut_fidelity_error(direct_transformed: np.ndarray, 
                        lut_transformed: np.ndarray) -> dict:
    """Compare direct transform vs LUT interpolation.
    
    Both in encoded [0,1] domain.
    """
    return delta_e_stats(direct_transformed, lut_transformed)

def neutral_drift_check(rgb_encoded: np.ndarray, threshold: float = 0.01) -> dict:
    """Check neutral axis drift: pixels that were neutral should stay neutral."""
    r, g, b = rgb_encoded[..., 0], rgb_encoded[..., 1], rgb_encoded[..., 2]
    # Neutral if all channels within threshold of each other
    chroma = np.maximum(np.abs(r - g), np.maximum(np.abs(g - b), np.abs(r - b)))
    neutral_mask = chroma < threshold
    if not neutral_mask.any():
        return {"n_neutral": 0, "max_chroma": 0.0}
    return {
        "n_neutral": int(neutral_mask.sum()),
        "max_chroma": float(chroma[neutral_mask].max()),
    }
