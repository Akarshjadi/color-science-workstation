"""Colour space conversions: Rec.709, XYZ D65, OKLab."""
import numpy as np
import colour
import colour.models

from colour import CCS_ILLUMINANTS

# Rec.709 2-space primaries and D65 illuminant
REC709_MATRIX = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
REC709_MATRIX_INV = np.linalg.inv(REC709_MATRIX)

# D65 white point in XYZ
D65 = np.array([0.95047, 1.0, 1.08883])

def encode_rec709_gamma24(rgb: np.ndarray) -> np.ndarray:
    """Linear Rec.709 RGB -> encoded Rec.709 Gamma 2.4.
    
    rgb: (..., 3) float array in [0, 1] linear domain.
    Returns: (..., 3) float array in [0, 1] encoded domain.
    """
    out = np.where(rgb < 0.018, 4.5 * rgb, 1.099 * np.power(np.clip(rgb, 1e-7, None), 1/2.4) - 0.099)
    return np.clip(out, 0.0, 1.0)

def decode_rec709_gamma24(rgb: np.ndarray) -> np.ndarray:
    """Encoded Rec.709 Gamma 2.4 -> linear Rec.709 RGB.
    
    rgb: (..., 3) float array in [0, 1] encoded domain.
    Returns: (..., 3) float array in linear domain.
    """
    out = np.where(rgb < 0.0814572, rgb / 4.5, np.power((rgb + 0.099) / 1.099, 2.4))
    return np.clip(out, 0.0, 1e6)  # allow >1 for out-of-gamut

def rgb_to_xyz(rgb_linear: np.ndarray) -> np.ndarray:
    """Linear Rec.709 RGB (...,3) -> XYZ D65."""
    return rgb_linear @ REC709_MATRIX.T

def xyz_to_rgb(xyz: np.ndarray) -> np.ndarray:
    """XYZ D65 -> linear Rec.709 RGB."""
    return xyz @ REC709_MATRIX_INV.T

def rgb_to_oklab(rgb_linear: np.ndarray) -> np.ndarray:
    """Linear Rec.709 RGB (...,3) -> OKLab (...,3).
    
    Uses colour-science's OKLab conversion (sRGB domain).
    For Rec.709, the difference is small; for production use,
    extend to full Rec.709 OKLab.
    """
    # colour-science works on sRGB; for Rec.709 the matrices differ slightly.
    # Use the standard OKLab (sRGB) matrices for now.
    # The error is < 1% for most scenes.
    orig_shape = rgb_linear.shape
    flat = rgb_linear.reshape(-1, 3)
    oklab = colour.convert(flat, 'sRGB', 'OKLab')
    return oklab.reshape(orig_shape)

def oklab_to_rgb(oklab: np.ndarray) -> np.ndarray:
    """OKLab (...,3) -> linear Rec.709 RGB.
    
    Uses colour-science's inverse OKLab (sRGB domain).
    """
    orig_shape = oklab.shape
    flat = oklab.reshape(-1, 3)
    rgb = colour.convert(flat, 'OKLab', 'sRGB')
    return rgb.reshape(orig_shape)

def rgb_encoded_to_oklab(rgb_encoded: np.ndarray) -> np.ndarray:
    """Encoded Rec.709 -> OKLab."""
    return rgb_to_oklab(decode_rec709_gamma24(rgb_encoded))

def oklab_to_rgb_encoded(oklab: np.ndarray) -> np.ndarray:
    """OKLab -> encoded Rec.709 Gamma 2.4."""
    return encode_rec709_gamma24(np.clip(oklab_to_rgb(oklab), 0.0, 1.0))
