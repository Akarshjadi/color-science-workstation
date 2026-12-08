"""Luminance computation and quantile-based monotonic luminance transfer."""
import numpy as np

def luminance_from_oklab(oklab: np.ndarray) -> np.ndarray:
    """Extract L channel from OKLab."""
    return oklab[..., 0]

def quantile_luminance_transfer(l_source: np.ndarray, l_ref: np.ndarray, 
                                  n_bins: int = 100, 
                                  lambda_luma: float = 0.10) -> np.ndarray:
    """Monotonic quantile-based luminance transfer.
    
    Blends source luminance distribution toward reference using lambda_luma.
    lambda_luma=0: source only. lambda_luma=1: reference only.
    
    Returns: transferred luminance array (same shape as l_source).
    """
    # Compute cumulative distributions (CDFs) via histogram
    bins = np.linspace(0.0, 1.0, n_bins)
    
    # Source CDF
    hist_s, _ = np.histogram(l_source.ravel(), bins=bins)
    hist_s = hist_s.astype(np.float64)
    cdf_s = np.cumsum(hist_s) / max(hist_s.sum(), 1.0)
    
    # Reference CDF
    hist_r, _ = np.histogram(l_ref.ravel(), bins=bins)
    hist_r = hist_r.astype(np.float64)
    cdf_r = np.cumsum(hist_r) / max(hist_r.sum(), 1.0)
    
    # For each source value, find its quantile in source, then map to that quantile in reference
    # Use interpolation on the binned CDFs
    quantiles = (l_source.ravel() - bins[0]) / (bins[-1] - bins[0])
    quantiles = np.clip(quantiles, 0.0, 1.0)
    
    # Source quantile -> reference value via inverse CDF
    # Use bin centers for inverse mapping
    bin_centers = (bins[:-1] + bins[1:]) / 2  # (n_bins-1,)
    n_centers = len(bin_centers)
    
    idx = quantiles * n_centers
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, n_centers - 1)
    i0 = np.clip(i0, 0, n_centers - 1)
    frac = idx - i0
    
    # Interpolate bin centers to get reference luminance values
    val_r = bin_centers[i0] * (1 - frac) + bin_centers[i1] * frac
    
    # Blend
    transferred = (1 - lambda_luma) * l_source.ravel() + lambda_luma * val_r
    
    return transferred.reshape(l_source.shape)
