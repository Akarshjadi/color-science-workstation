"""LUT interpolation: trilinear evaluation of .cube on arbitrary RGB values."""
import numpy as np
from .cube_writer import read_cube

class LUTInterpolator:
    """Trilinear interpolation on 3D LUT."""
    
    def __init__(self, cube_path: str):
        self.values, self.resolution = read_cube(cube_path)
        self.values = self.values.reshape(self.resolution, self.resolution, self.resolution, 3)
    
    def evaluate(self, rgb: np.ndarray) -> np.ndarray:
        """Trilinear interpolate LUT at RGB points.
        
        rgb: (..., 3) float array in [0, 1] encoded domain.
        Returns: (..., 3) interpolated values.
        """
        res = self.resolution
        rgb = np.clip(rgb, 0.0, 1.0)
        
        # Scale to lattice indices
        idx = rgb * (res - 1)
        i0 = np.floor(idx).astype(int)
        i1 = np.minimum(i0 + 1, res - 1)
        frac = idx - i0
        
        i0 = np.clip(i0, 0, res - 1)
        
        # 8 corner values
        c000 = self.values[i0[..., 0], i0[..., 1], i0[..., 2]]
        c100 = self.values[i1[..., 0], i0[..., 1], i0[..., 2]]
        c010 = self.values[i0[..., 0], i1[..., 1], i0[..., 2]]
        c110 = self.values[i1[..., 0], i1[..., 1], i0[..., 2]]
        c001 = self.values[i0[..., 0], i0[..., 1], i1[..., 2]]
        c101 = self.values[i1[..., 0], i0[..., 1], i1[..., 2]]
        c011 = self.values[i0[..., 0], i1[..., 1], i1[..., 2]]
        c111 = self.values[i1[..., 0], i1[..., 1], i1[..., 2]]
        
        fr = frac[..., 0:1]
        fg = frac[..., 1:2]
        fb = frac[..., 2:3]
        
        # Bilinear then trilinear
        c00 = c000 * (1 - fr) + c100 * fr
        c01 = c001 * (1 - fr) + c101 * fr
        c10 = c010 * (1 - fr) + c110 * fr
        c11 = c011 * (1 - fr) + c111 * fr
        
        c0 = c00 * (1 - fg) + c10 * fg
        c1 = c01 * (1 - fg) + c11 * fg
        
        out = c0 * (1 - fb) + c1 * fb
        return out
