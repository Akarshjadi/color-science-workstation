"""Sliced Wasserstein transport for 2D chroma transfer."""
import numpy as np
from typing import List, Tuple, Optional

class SlicedWassersteinTransfer:
    """2D sliced Wasserstein distance minimiser for chroma transfer.
    
    Projects chroma samples onto multiple directions, sorts, matches quantiles,
    and builds monotonic interpolation mappings per projection.
    """
    
    def __init__(self, 
                 n_projections: int = 256,
                 n_iterations: int = 3,
                 seed: int = 42,
                 extrapolation: str = "bounded"):
        self.n_projections = n_projections
        self.n_iterations = n_iterations
        self.seed = seed
        self.extrapolation = extrapolation
        self.directions: Optional[np.ndarray] = None
        self.mappings: List[np.ndarray] = []
        self.knots: List[np.ndarray] = []
    
    def fit(self, source_chroma: np.ndarray, reference_chroma: np.ndarray) -> None:
        """Fit the transport mapping.
        
        source_chroma, reference_chroma: (N, 2) arrays of OKLab a,b chroma.
        """
        rng = np.random.default_rng(self.seed)
        
        # Random unit directions in 2D
        angles = rng.uniform(0, 2 * np.pi, self.n_projections)
        self.directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        
        self.mappings = []
        self.knots = []
        
        for _ in range(self.n_iterations):
            for i, d in enumerate(self.directions):
                # Project
                proj_s = source_chroma @ d
                proj_r = reference_chroma @ d
                
                # Sort and match quantiles
                proj_s_sorted = np.sort(proj_s)
                proj_r_sorted = np.sort(proj_r)
                
                # Build interpolation knots: source quantiles -> reference values
                n_knots = min(256, len(proj_s_sorted), len(proj_r_sorted))
                if n_knots < 2:
                    continue
                idx_s = np.linspace(0, len(proj_s_sorted) - 1, n_knots).astype(int)
                idx_r = np.linspace(0, len(proj_r_sorted) - 1, n_knots).astype(int)
                
                s_knots = proj_s_sorted[idx_s]
                r_knots = proj_r_sorted[idx_r]
                
                # Ensure monotonic (should be since both sorted)
                self.knots.append(np.stack([s_knots, r_knots], axis=1))
            
            # Average the projection contributions to get a better mapping
            # (simplified: just store per-projection mappings)
        
        # Build final mapping: for each projection, interpolate
        # Store as (n_projections, n_knots, 2) array
        self.mappings = np.array(self.knots)
    
    def transform(self, chroma: np.ndarray) -> np.ndarray:
        """Apply the fitted mapping to new chroma points.
        
        chroma: (N, 2) array of OKLab a,b chroma.
        Returns: (N, 2) transferred chroma.
        """
        if self.directions is None:
            raise ValueError("Must call fit() before transform()")
        
        out = np.zeros_like(chroma, dtype=np.float64)
        n = chroma.shape[0]
        
        for i, d in enumerate(self.directions):
            if i >= len(self.mappings):
                break
            knots = self.mappings[i]
            if knots is None or len(knots) < 2:
                continue
            proj_in = chroma @ d  # (N,)
            s_vals = knots[:, 0]
            r_vals = knots[:, 1]
            proj_out = np.interp(proj_in, s_vals, r_vals)
            # Project back: out += proj_out * d
            out += proj_out[:, None] * d[None, :]
        
        # Scale by number of projections that actually contributed
        n_contrib = sum(1 for i in range(len(self.mappings)) 
                       if self.mappings[i] is not None and len(self.mappings[i]) >= 2)
        if n_contrib > 0:
            out /= n_contrib
        
        return out
