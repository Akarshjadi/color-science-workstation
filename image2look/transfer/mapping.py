"""Continuous transformation model: reusable LUT lattice evaluation."""
import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
import json

@dataclass
class TransformModel:
    """Reusable colour transformation model.
    
    Stores all parameters needed to evaluate the transform on arbitrary RGB lattice points
    without re-running the optimal transport.
    """
    # Algorithm
    method: str = "conditional-sot"
    version: str = "1.0"
    seed: int = 42
    
    # Parameters
    chroma_strength: float = 0.55
    luminance_strength: float = 0.10
    neutral_protection: bool = True
    gamut_compression: bool = True
    
    # Conditional SOT parameters
    n_tonal_regions: int = 8
    n_projections: int = 256
    n_iterations: int = 3
    samples_per_region: int = 5000
    extrapolation: str = "bounded"
    
    # Luminance region bounds
    region_luma_bounds: Optional[list] = None
    
    # Projection directions (n_projections, 2)
    directions: Optional[np.ndarray] = None
    
    # Per-region knots: list of (n_projections, n_knots, 2) arrays
    region_knots: list = field(default_factory=list)
    
    # Colour space info
    source_space: str = "rec709-gamma24"
    reference_space: str = "auto"
    output_domain: str = "rec709-gamma24"
    
    # Input hashes
    source_hash: str = ""
    reference_hash: str = ""
    
    # Metadata
    created: str = ""
    input_shapes: dict = field(default_factory=dict)
    
    def to_npz(self, path: str) -> None:
        """Serialise to NumPy .npz file."""
        arrays = {
            "method": np.array(self.method),
            "version": np.array(self.version),
            "seed": np.array(self.seed, dtype=np.int32),
            "chroma_strength": np.array(self.chroma_strength, dtype=np.float64),
            "luminance_strength": np.array(self.luminance_strength, dtype=np.float64),
            "neutral_protection": np.array(self.neutral_protection, dtype=np.int8),
            "gamut_compression": np.array(self.gamut_compression, dtype=np.int8),
            "n_tonal_regions": np.array(self.n_tonal_regions, dtype=np.int32),
            "n_projections": np.array(self.n_projections, dtype=np.int32),
            "n_iterations": np.array(self.n_iterations, dtype=np.int32),
            "samples_per_region": np.array(self.samples_per_region, dtype=np.int32),
            "extrapolation": np.array(self.extrapolation),
            "region_luma_bounds": np.array(self.region_luma_bounds, dtype=np.float64) if self.region_luma_bounds else np.zeros(0),
            "directions": self.directions if self.directions is not None else np.zeros(0),
            "source_hash": np.array(self.source_hash),
            "reference_hash": np.array(self.reference_hash),
            "source_space": np.array(self.source_space),
            "reference_space": np.array(self.reference_space),
            "output_domain": np.array(self.output_domain),
        }
        
        # Store each region's knots as separate arrays
        for i, knot_arr in enumerate(self.region_knots):
            if knot_arr is not None:
                arrays[f"region_knots_{i}"] = np.array(knot_arr, dtype=np.float64)
        
        np.savez_compressed(path, **arrays)
    
    @classmethod
    def from_npz(cls, path: str) -> "TransformModel":
        """Load from .npz file."""
        data = np.load(path, allow_pickle=True)
        
        model = cls()
        model.method = str(data["method"])
        model.version = str(data["version"])
        model.seed = int(data["seed"])
        model.chroma_strength = float(data["chroma_strength"])
        model.luminance_strength = float(data["luminance_strength"])
        model.neutral_protection = bool(data["neutral_protection"])
        model.gamut_compression = bool(data["gamut_compression"])
        model.n_tonal_regions = int(data["n_tonal_regions"])
        model.n_projections = int(data["n_projections"])
        model.n_iterations = int(data["n_iterations"])
        model.samples_per_region = int(data["samples_per_region"])
        model.extrapolation = str(data["extrapolation"])
        model.source_hash = str(data["source_hash"])
        model.reference_hash = str(data["reference_hash"])
        model.source_space = str(data["source_space"])
        model.reference_space = str(data["reference_space"])
        model.output_domain = str(data["output_domain"])
        
        if "region_luma_bounds" in data and len(data["region_luma_bounds"]) > 0:
            model.region_luma_bounds = data["region_luma_bounds"].tolist()
        
        if "directions" in data and len(data["directions"]) > 0:
            model.directions = data["directions"]
        
        # Load region knots
        model.region_knots = []
        for i in range(model.n_tonal_regions):
            key = f"region_knots_{i}"
            if key in data:
                model.region_knots.append(data[key])
            else:
                model.region_knots.append(None)
        
        return model
    
    def to_run_json(self, path: str, lut_settings: dict = None, package_versions: dict = None) -> None:
        """Write run.json metadata file."""
        run = {
            "method": self.method,
            "version": self.version,
            "seed": self.seed,
            "chroma_strength": self.chroma_strength,
            "luminance_strength": self.luminance_strength,
            "neutral_protection": self.neutral_protection,
            "gamut_compression": self.gamut_compression,
            "n_tonal_regions": self.n_tonal_regions,
            "n_projections": self.n_projections,
            "n_iterations": self.n_iterations,
            "samples_per_region": self.samples_per_region,
            "extrapolation": self.extrapolation,
            "region_luma_bounds": self.region_luma_bounds,
            "source_space": self.source_space,
            "reference_space": self.reference_space,
            "output_domain": self.output_domain,
            "source_hash": self.source_hash,
            "reference_hash": self.reference_hash,
            "created": self.created,
            "input_shapes": self.input_shapes,
        }
        if lut_settings:
            run["lut_settings"] = lut_settings
        if package_versions:
            run["package_versions"] = package_versions
        
        with open(path, "w") as f:
            json.dump(run, f, indent=2, default=str)
