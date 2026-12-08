"""Transfer function implementations with pinned conventions."""
import numpy as np

def encode_gamma24(linear: np.ndarray) -> np.ndarray:
    """Linear -> Gamma 2.4 encoded."""
    out = np.where(linear < 0.018, 4.5 * linear, 1.099 * np.power(np.clip(linear, 1e-7, None), 1/2.4) - 0.099)
    return np.clip(out, 0.0, 1.0)

def decode_gamma24(encoded: np.ndarray) -> np.ndarray:
    """Gamma 2.4 encoded -> linear."""
    out = np.where(encoded < 0.0814572, encoded / 4.5, np.power((encoded + 0.099) / 1.099, 2.4))
    return out

def encode_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear sRGB -> sRGB encoded."""
    out = np.where(linear < 0.0031308, 12.92 * linear, 1.055 * np.power(np.clip(linear, 1e-7, None), 1/2.4) - 0.055)
    return np.clip(out, 0.0, 1.0)

def decode_srgb(encoded: np.ndarray) -> np.ndarray:
    """sRGB encoded -> linear sRGB."""
    out = np.where(encoded < 0.04045, encoded / 12.92, np.power((encoded + 0.055) / 1.055, 2.4))
    return out
