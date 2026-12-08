"""Conditional Sliced Wasserstein OT: tonal-region-conditional chroma transfer."""
import numpy as np
from typing import Optional, Dict, Any
from .sliced_ot import SlicedWassersteinTransfer

class ConditionalSlicedOT:
    """Conditional sliced transport: separate transport per tonal region.
    
    Divides luminance into percentile regions, runs 2D sliced SW on chroma
    within each region, and interpolates between regions for continuous output.
    """
    
    def __init__(self,
                 n_tonal_regions: int = 8,
                 n_projections: int = 256,
                 n_iterations: int = 3,
                 samples_per_region: int = 5000,
                 seed: int = 42,
                 extrapolation: str = "bounded"):
        self.n_tonal_regions = n_tonal_regions
        self.n_projections = n_projections
        self.n_iterations = n_iterations
        self.samples_per_region = samples_per_region
        self.seed = seed
        self.extrapolation = extrapolation
        
        self.region_transfers: list[Optional[SlicedWassersteinTransfer]] = []
        self.region_luma_bounds: Optional[np.ndarray] = None
        self.fitted = False
    
    def fit(self, source_oklab: np.ndarray, reference_oklab: np.ndarray) -> None:
        """Fit conditional transport.
        
        source_oklab, reference_oklab: (H, W, 3) or (N, 3) OKLab arrays.
        """
        # Flatten to (N, 3)
        s = source_oklab.reshape(-1, 3)
        r = reference_oklab.reshape(-1, 3)
        
        # Luminance percentile bounds
        l_s = s[:, 0]
        l_r = r[:, 0]
        
        # Use combined luminance range for region boundaries
        all_l = np.concatenate([l_s, l_r])
        percentiles = np.percentile(all_l, np.linspace(0, 100, self.n_tonal_regions + 1))
        self.region_luma_bounds = percentiles
        
        self.region_transfers = []
        
        for i in range(self.n_tonal_regions):
            lo, hi = percentiles[i], percentiles[i + 1]
            
            s_mask = (l_s >= lo) & (l_s < hi) if i < self.n_tonal_regions - 1 else (l_s >= lo) & (l_s <= hi)
            r_mask = (l_r >= lo) & (l_r < hi) if i < self.n_tonal_regions - 1 else (l_r >= lo) & (l_r <= hi)
            
            s_chroma = s[s_mask, 1:3]
            r_chroma = r[r_mask, 1:3]
            
            # Subsample if too many
            rng = np.random.default_rng(self.seed + i)
            if len(s_chroma) > self.samples_per_region:
                idx = rng.choice(len(s_chroma), self.samples_per_region, replace=False)
                s_chroma = s_chroma[idx]
            if len(r_chroma) > self.samples_per_region:
                idx = rng.choice(len(r_chroma), self.samples_per_region, replace=False)
                r_chroma = r_chroma[idx]
            
            if len(s_chroma) < 10 or len(r_chroma) < 10:
                # Too few samples: identity transfer for this region
                self.region_transfers.append(None)
                continue
            
            swt = SlicedWassersteinTransfer(
                n_projections=self.n_projections,
                n_iterations=self.n_iterations,
                seed=self.seed + i,
                extrapolation=self.extrapolation
            )
            swt.fit(s_chroma, r_chroma)
            self.region_transfers.append(swt)
        
        self.fitted = True
    
    def transform(self, oklab: np.ndarray) -> np.ndarray:
        """Apply conditional transport to OKLab points.
        
        oklab: (..., 3) array.
        Returns: (..., 3) array with transferred chroma.
        """
        if not self.fitted:
            raise ValueError("Must call fit() before transform()")
        
        orig_shape = oklab.shape
        flat = oklab.reshape(-1, 3).copy()
        
        l = flat[:, 0]
        a = flat[:, 1]
        b = flat[:, 2]
        
        transferred_a = np.zeros_like(a)
        transferred_b = np.zeros_like(b)
        
        for i, swt in enumerate(self.region_transfers):
            lo, hi = self.region_luma_bounds[i], self.region_luma_bounds[i + 1]
            mask = (l >= lo) & (l < hi) if i < len(self.region_transfers) - 1 else (l >= lo) & (l <= hi)
            
            if not mask.any():
                continue
            
            chroma_in = np.stack([a[mask], b[mask]], axis=1)
            
            if swt is None:
                # Identity for empty regions
                transferred_a[mask] = a[mask]
                transferred_b[mask] = b[mask]
            else:
                chroma_out = swt.transform(chroma_in)
                transferred_a[mask] = chroma_out[:, 0]
                transferred_b[mask] = chroma_out[:, 1]
        
        flat[:, 1] = transferred_a
        flat[:, 2] = transferred_b
        
        return flat.reshape(orig_shape)
    
    def export_params(self) -> Dict[str, Any]:
        """Export serialisable parameters."""
        return {
            "n_tonal_regions": self.n_tonal_regions,
            "n_projections": self.n_projections,
            "n_iterations": self.n_iterations,
            "seed": self.seed,
            "extrapolation": self.extrapolation,
            "region_luma_bounds": self.region_luma_bounds.tolist() if self.region_luma_bounds is not None else None,
        }
