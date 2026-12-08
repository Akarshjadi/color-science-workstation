"""Iridas .cube LUT writer."""
import numpy as np
from pathlib import Path

def write_cube(path: str, values: np.ndarray, resolution: int) -> None:
    """Write Iridas .cube file.
    
    values: (resolution^3, 3) float array.
    Order: R fastest, G middle, B slowest.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w") as f:
        f.write(f"LUT_3D_SIZE {resolution}\n")
        f.write("DOMAIN_MIN 0.0 0.0 0.0\n")
        f.write("DOMAIN_MAX 1.0 1.0 1.0\n")
        # .cube files typically just list R G B values, one line per entry
        for row in values:
            f.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}\n")
    
    # Verify
    assert len(values) == resolution ** 3, f"LUT size mismatch: {len(values)} != {resolution}^3"
    assert np.all(np.isfinite(values)), "LUT contains non-finite values"

def read_cube(path: str) -> tuple[np.ndarray, int]:
    """Read Iridas .cube file. Returns (values, resolution)."""
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    
    resolution = 0
    values = []
    for line in lines:
        if line.startswith("LUT_3D_SIZE"):
            resolution = int(line.split()[-1])
        elif line.startswith("DOMAIN_"):
            continue
        else:
            parts = line.split()
            if len(parts) == 3:
                values.append([float(x) for x in parts])
    
    arr = np.array(values, dtype=np.float64)
    return arr, resolution
