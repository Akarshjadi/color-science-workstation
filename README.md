# Image2Look Engine

Reference-based colour transfer and 3D LUT generation for DaVinci Resolve.

## Quick Start

```bash
cd ~/Image2NodeEngine
source .venv/bin/activate

# Generate synthetic test images
python3 -c "from image2look.benchmark.experiment_runner import generate_synthetic_test_images; generate_synthetic_test_images('benchmark_data')"

# Build a look
image2look build \
    --source benchmark_data/daylight_source.png \
    --reference benchmark_data/daylight_reference.png \
    --out output/my_look

# Validate LUT
image2look validate-lut output/my_look/look_65.cube
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `image2look build` | Full pipeline: transfer → LUTs → previews → metrics |
| `image2look compare` | Run all baselines side-by-side |
| `image2look validate-lut` | Check a .cube file |
| `image2look reproduce` | Load run.json metadata |
| `image2look info` | Show engine version info |

## Output Structure

```
output/my_look/
  look_33.cube          # 33^3 Iridas LUT
  look_65.cube         # 65^3 Iridas LUT
  transform_model.npz  # Reusable transformation parameters
  run.json             # Full run metadata
  preview_subtle.png   # 35% chroma strength
  preview_balanced.png # 55% chroma strength
  preview_strong.png   # 75% chroma strength
  comparison.png       # Source vs. graded side-by-side
  contact_sheet.png    # All methods in one image
  analysis.json        # Diagnostics + metrics
  run_report.md        # Human-readable summary
```

## Architecture

```
image2look/
  cli.py           # Typer CLI
  pipeline.py      # Main build pipeline
  io/
    image_loader.py    # ICC-aware image loading
  colorscience/
    conversion.py      # Rec.709 ↔ OKLab
    luminance.py       # Quantile luminance transfer
    gamut_mapping.py   # Chroma compression
  transfer/
    reinhard.py        # Baseline A
    covariance.py      # Baseline B
    sliced_ot.py       # Sliced Wasserstein
    conditional_ot.py  # Production candidate
    mapping.py         # TransformModel serialisation
  lut/
    lattice.py         # LUT grid generation
    cube_writer.py     # Iridas .cube I/O
    interpolation.py   # Trilinear LUT evaluation
  preview/
    renderer.py        # Contact sheets, comparisons
    diagnostics.py     # Clipping/gamut stats
  benchmark/
    metrics.py         # Delta E 2000, LUT fidelity
    experiment_runner.py  # Synthetic test data
```

## Dependencies

numpy, scipy, opencv-python-headless, Pillow, colour-science, POT, pydantic, typer, matplotlib

## DaVinci Resolve

The .cube LUTs are standard Iridas format. Load them in Resolve's
Colour page → LUT manager. The 65^3 LUT is recommended for best quality.
