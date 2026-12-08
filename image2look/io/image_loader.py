"""Image loading with ICC profile inspection."""
import numpy as np
from PIL import Image, ImageCms
from typing import Optional, Tuple
import os
import hashlib, io
import warnings

def load_image(path: str) -> Tuple[np.ndarray, dict]:
    """Load image, return (rgb_float_array, profile_info).
    
    rgb: (H, W, 3) float64 array in [0, 1] encoded sRGB (or as tagged).
    profile_info: dict with 'profile' (bytes or None), 'profile_name', 'assumed'.
    """
    img = Image.open(path)
    img = img.convert("RGB")
    
    # Get ICC profile
    profile_info = {"profile": None, "profile_name": None, "assumed": False}
    icc_data = img.info.get("icc_profile")
    if icc_data:
        profile_info["profile"] = icc_data
        try:
            prof = ImageCms.ImageCmsProfile(ImageCms.ImageCmsImageProfile(io.BytesIO(icc_data)))
            profile_info["profile_name"] = prof.description or prof.product
        except Exception:
            profile_info["profile_name"] = "unknown"
    else:
        profile_info["assumed"] = True
        profile_info["profile_name"] = "sRGB (assumed)"
    
    # Convert to float [0,1]
    arr = np.array(img, dtype=np.float64) / 255.0
    
    return arr, profile_info

def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Load RGB image from in-memory bytes, return (H,W,3) float64 [0,1].

    Preserves true bit-depth: 16-bit TIFF/PNG are read as I;16 (or via
    tifffile for TIFF) and normalized by their actual max (65535), NOT
    crushed to 8-bit — this keeps P02 shadow telemetry and avoids banding.
    """
    buf = io.BytesIO(data)

    # --- 16-bit TIFF (canonical high-bit-depth container) ---
    if data[:4] in (b"II*\0", b"MM\0*"):
        try:
            import tifffile
            arr = np.atleast_3d(tifffile.imread(buf)).astype(np.float64)
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            # normalize: 16-bit data peaks near 65535; 8-bit near 255
            scale = 65535.0 if arr.max() > 1000 else 255.0
            return np.clip(arr / scale, 0.0, 1.0)
        except Exception:
            pass

    img = Image.open(io.BytesIO(data))
    # 16-bit modes: I;16 / I16 / I (32-bit int) -> keep depth, normalize by max
    if (img.mode or "") in ("I;16", "I16", "I", "I;16B", "I;16L") or "16" in str(img.mode):
        raw = np.array(img)
        if raw.ndim == 2:
            raw = np.repeat(raw[..., None], 3, axis=2)
        raw = raw.astype(np.float64)
        scale = 65535.0 if raw.max() > 1000 else 255.0
        return np.clip(raw / scale, 0.0, 1.0)

    # Standard 8-bit path
    img = img.convert("RGB")
    return np.array(img, dtype=np.float64) / 255.0


def compute_hash(path: str) -> str:
    """SHA-256 hash of image file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
