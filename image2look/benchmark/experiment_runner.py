"""Synthetic test image generation and benchmark runner."""
import numpy as np
from pathlib import Path

def generate_synthetic_test_images(out_dir: str) -> dict:
    """Generate synthetic source/reference test pairs.
    
    Returns: dict mapping category -> {'source': path, 'reference': path}
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # 1. Natural daylight: blue sky, green landscape
    rng = np.random.default_rng(42)
    source = np.zeros((216, 384, 3), dtype=np.float64)
    source[:108, :] = [0.55, 0.70, 0.85]  # sky
    source[108:, :] = [0.25, 0.45, 0.20]   # ground
    source += rng.normal(0, 0.02, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref[:, :, 0] = ref[:, :, 0] * 0.8 + 0.1  # warmer
    ref[:, :, 2] = ref[:, :, 2] * 0.7 + 0.05  # less blue
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "daylight", source, ref, results)
    
    # 2. Warm indoor light
    source = np.zeros((216, 384, 3), dtype=np.float64)
    source[:, :, 0] = 0.6 + rng.normal(0, 0.05, (216, 384))
    source[:, :, 1] = 0.4 + rng.normal(0, 0.05, (216, 384))
    source[:, :, 2] = 0.2 + rng.normal(0, 0.05, (216, 384))
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref[:, :, 2] = ref[:, :, 2] * 0.5 + 0.3  # push toward teal
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "warm_indoor", source, ref, results)
    
    # 3. Night scene
    source = np.zeros((216, 384, 3), dtype=np.float64)
    source[:, :] = 0.05
    source[:54, :] = 0.1  # moonlight
    source += rng.normal(0, 0.01, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref *= 0.8  # darker
    ref[:, :, 2] += 0.15  # bluer
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "night", source, ref, results)
    
    # 4. Portrait
    source = np.zeros((216, 384, 3), dtype=np.float64)
    # Skin tones
    source[:, :, 0] = 0.6 + rng.normal(0, 0.08, (216, 384))
    source[:, :, 1] = 0.4 + rng.normal(0, 0.06, (216, 384))
    source[:, :, 2] = 0.3 + rng.normal(0, 0.05, (216, 384))
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref[:, :, 0] += 0.05  # slightly warmer skin
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "portrait", source, ref, results)
    
    # 5. Mixed lighting
    source = np.zeros((216, 384, 3), dtype=np.float64)
    half = 384 // 2
    source[:, :half] = [0.7, 0.5, 0.3]  # warm side
    source[:, half:] = [0.3, 0.4, 0.7]  # cool side
    source += rng.normal(0, 0.03, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref[:, :, 2] += 0.1  # overall bluer
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "mixed_lighting", source, ref, results)
    
    # 6. High contrast
    source = np.zeros((216, 384, 3), dtype=np.float64)
    for i in range(384):
        v = i / 383
        source[:, i] = [v, v, v]
    source += rng.normal(0, 0.02, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref = np.clip((ref - 0.2) * 1.5, 0, 1)  # boosted contrast
    ref[:, :, 2] += 0.05
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "high_contrast", source, ref, results)
    
    # 7. Faded vintage
    source = np.zeros((216, 384, 3), dtype=np.float64)
    source[:, :] = 0.5
    source += rng.normal(0, 0.1, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref = ref * 0.7 + 0.1  # lifted blacks
    ref[:, :, 0] += 0.08  # warm
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "faded_vintage", source, ref, results)
    
    # 8. Cool cinematic
    source = np.zeros((216, 384, 3), dtype=np.float64)
    source[:, :] = [0.4, 0.5, 0.55]
    source += rng.normal(0, 0.05, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref[:, :, 2] += 0.15  # cooler
    ref[:, :, 0] -= 0.05
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "cool_cinematic", source, ref, results)
    
    # 9. Warm cinematic
    source = np.zeros((216, 384, 3), dtype=np.float64)
    source[:, :] = [0.5, 0.45, 0.4]
    source += rng.normal(0, 0.05, source.shape)
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    ref[:, :, 0] += 0.1  # warmer
    ref[:, :, 2] -= 0.05
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "warm_cinematic", source, ref, results)
    
    # 10. Monochrome
    source = np.zeros((216, 384, 3), dtype=np.float64)
    gray = np.linspace(0.0, 1.0, 384)
    for i in range(384):
        source[:, i] = gray[i]
    source = np.tile(source[0:216, 0:1, :], (216, 384, 1))
    source = np.clip(source, 0, 1)
    
    ref = source.copy()
    # Slight blue tint in shadows, warm in highlights
    gray_val = source[..., 0]  # shape (216, 384)
    ref[..., 2] += 0.02 * (1 - gray_val)
    ref[..., 0] += 0.02 * gray_val
    ref = np.clip(ref, 0, 1)
    
    _save_pair(out_dir, "monochrome", source, ref, results)
    
    return results

def _save_pair(out_dir: str, name: str, source: np.ndarray, ref: np.ndarray, results: dict) -> None:
    from PIL import Image
    src_path = Path(out_dir) / f"{name}_source.png"
    ref_path = Path(out_dir) / f"{name}_reference.png"
    
    img_s = (np.clip(source, 0, 1) * 255).astype(np.uint8)
    img_r = (np.clip(ref, 0, 1) * 255).astype(np.uint8)
    
    Image.fromarray(img_s).save(src_path)
    Image.fromarray(img_r).save(ref_path)
    
    results[name] = {"source": str(src_path), "reference": str(ref_path)}
