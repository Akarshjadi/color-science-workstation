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





## V3 Color-Science Workstation (Web UI)

A live, browser-based DI workstation: supply a **source** + **reference**, press
Generate, and the backend solves a 9-node DaVinci Resolve grade. The UI is a
**pure renderer** of the `POST /api/generate` contract — every node, slider,
scope, ΔE and P-value comes from the backend response (zero hardcoding).

```bash
# run the workstation
cd ~/Image2NodeEngine
# point it at a local MLX Qwen model (machine-agnostic; falls back to the
# hosted MLX-community id if unset)
I2N_MLX_MODEL=/tmp/Qwen2.5-VL-7B-MLX \
    .venv/bin/python3 image2look/ui_v3_workstation.py --port 8766
# open http://localhost:8766
```

### Endpoints
| Endpoint | Purpose |
|---|---|
| `POST /api/generate` | solve a grade (full / fast / mps_only modes) → preview, 9-node recipe, ΔE, P-values |
| `GET /api/scopes?frame=source\|reference\|output` | exact spec-matrix waveform / parade / vectorscope / CIE (verified DWG & BT.709 & DaVinci-Intermediate matrices) |
| `GET /api/node_templates` | self-describing node templates (min/max/step controls) |
| `GET /api/lut?size=33` | bake the current grade to a `.cube` |
| `GET /api/runs` · `GET /api/runs/load?ts=` | list / re-hydrate persisted runs (undo-able) |

### Accuracy & tuning
- **CIEDE2000** ΔE (CIELAB/D65, `colour.difference.delta_E_CIE2000`) — the
  perceptual metric Resolve reports, not a crude L-diff.
- **Solver precision** (Pass-B): `fast` (30 iters) / `standard` (60) /
  `high` (150, lower LR) + `iterations` / `optimizer` overrides. More
  iterations → lower loss → better ΔE.
- **16-bit depth** preserved end-to-end (TIFF/PNG) so shadow telemetry is real.
- **DaVinci-Intermediate** working space (OETF/EOTF, 0.18 lin → 0.336 DI).
- **Operator parity**: HDR Wheels, Color Slice, Color Warper — differentiable.

### DaVinci Resolve export
`resolve_integration/build_powergrade.py`
- `--drx-template` — inject a 9-node `.drx` graph (needs a Resolve-exported
  blank template; SkinTone gallery stills have no node params).
- `--hybrid-lut` — bake non-linear nodes to a 33³ `.cube` + keep the linear
  nodes live in `live_nodes.json`.

## Tests & CI

```bash
# color-science gates (no torch/MLX — runs in a tiny container)
pytest tests/test_colorscience_gates.py tests/test_identity.py

# full suite (needs the venv with torch/mlx on Apple Silicon)
pytest
```

GitHub Actions (`.github/workflows/ci.yml`) runs on every push/PR:
- **gates** — exact color-science: DWG/BT.709/DI round-trips, CIEDE2000, LUT idempotency
- **smoke** — boot the workstation headless, verify `/api/scopes` + `/api/node_templates`
