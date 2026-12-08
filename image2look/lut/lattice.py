"""LUT lattice generation."""
import numpy as np

def generate_lattice(resolution: int) -> np.ndarray:
    """Generate RGB lattice points for LUT baking.
    
    Returns: (resolution^3, 3) float array in [0, 1] encoded domain.
    Traversal order: R fastest, G middle, B slowest (standard .cube order).
    """
    r = np.linspace(0.0, 1.0, resolution)
    g = np.linspace(0.0, 1.0, resolution)
    b = np.linspace(0.0, 1.0, resolution)
    
    R, G, B = np.meshgrid(r, g, b, indexing="ij")
    lattice = np.stack([R.ravel(), G.ravel(), B.ravel()], axis=1)
    return lattice

def evaluate_lut_on_lattice(transform_fn, lattice: np.ndarray, 
                             batch_size: int = 10000) -> np.ndarray:
    """Evaluate transform on lattice points in batches.
    
    transform_fn: callable taking (..., 3) array, returning (..., 3) array.
    Returns: (N, 3) float array of transformed values.
    """
    n = len(lattice)
    out = np.zeros_like(lattice)
    for i in range(0, n, batch_size):
        batch = lattice[i:i+batch_size]
        out[i:i+batch_size] = transform_fn(batch)
    return out
