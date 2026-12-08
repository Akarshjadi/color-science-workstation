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

def compute_hash(path: str) -> str:
    """SHA-256 hash of image file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
