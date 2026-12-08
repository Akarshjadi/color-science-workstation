"""Reinhard colour transfer: mean/std matching in perceptual space."""
import numpy as np

def reinhard_transfer(source_linear: np.ndarray, 
                       reference_linear: np.ndarray,
                       chroma_strength: float = 0.55,
                       luma_strength: float = 0.10,
                       seed: int = 42) -> np.ndarray:
    """Apply Reinhard-style colour transfer.
    
    source_linear, reference_linear: (H, W, 3) linear Rec.709 RGB in [0,1].
    
    Returns: (H, W, 3) transferred linear RGB.
    """
    # Compute means and stds per channel
    s_mean = source_linear.reshape(-1, 3).mean(axis=0)
    s_std = source_linear.reshape(-1, 3).std(axis=0)
    r_mean = reference_linear.reshape(-1, 3).mean(axis=0)
    r_std = reference_linear.reshape(-1, 3).std(axis=0)
    
    # Avoid division by zero
    s_std_safe = np.where(s_std < 1e-7, 1e-7, s_std)
    
    # Blend: source mean + strength * (ref mean - src mean), same for std
    transfer_mean = s_mean + chroma_strength * (r_mean - s_mean)
    transfer_std = s_std_safe + chroma_strength * (r_std - s_std_safe)
    
    # Apply per-pixel: normalize source, re-normalize with target stats
    normalized = (source_linear - s_mean[None, None, :]) / s_std_safe[None, None, :]
    transferred = normalized * transfer_std[None, None, :] + transfer_mean[None, None, :]
    
    # Clip to valid range
    return np.clip(transferred, 0.0, 1.0)
