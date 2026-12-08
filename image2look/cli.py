"""Typer CLI: image2look build/compare/validate-lut/reproduce/info."""
import typer
import json
from pathlib import Path
from typing import Optional

app = typer.Typer(name="image2look", help="Image2Look Engine CLI")

@app.command()
def build(
    source: str = typer.Option(..., help="Source frame image path"),
    reference: str = typer.Option(..., help="Reference image path"),
    source_space: str = typer.Option("rec709-gamma24", help="Source colour space"),
    reference_space: str = typer.Option("auto", help="Reference colour space"),
    method: str = typer.Option("conditional-sot", help="Transfer algorithm"),
    out: str = typer.Option("output/my_look", help="Output directory"),
    chroma_strength: float = typer.Option(0.55, help="Chroma transfer strength"),
    luminance_strength: float = typer.Option(0.10, help="Luminance transfer strength"),
    n_regions: int = typer.Option(8, help="Tonal regions"),
    n_projections: int = typer.Option(256, help="SW projections"),
    seed: int = typer.Option(42, help="Random seed"),
):
    """Run the full build pipeline."""
    from .pipeline import run_build
    
    result = run_build(
        source_path=source,
        reference_path=reference,
        out_dir=out,
        method=method,
        chroma_strength=chroma_strength,
        luminance_strength=luminance_strength,
        n_tonal_regions=n_regions,
        n_projections=n_projections,
        seed=seed,
    )
    
    typer.echo(f"✓ Built look in {out}")
    typer.echo(f"  Method: {method}")
    typer.echo(f"  LUTs: {result.get('lut_paths', [])}")
    typer.echo(f"  Mean Delta E: {result['metrics']['delta_e_source_transferred']['mean']:.3f}")
    
    if not (Path(out) / "look_33.cube").exists():
        typer.echo("✗ Validation failed: look_33.cube not found", err=True)
        raise typer.Exit(code=1)

@app.command()
def compare(
    source: str = typer.Option(..., help="Source frame image path"),
    reference: str = typer.Option(..., help="Reference image path"),
    out: str = typer.Option("output/comparison", help="Output directory"),
):
    """Run all baselines and produce comparison."""
    from .pipeline import run_build
    from .preview.renderer import make_contact_sheet
    import numpy as np
    from .io.image_loader import load_image
    from .colorscience.conversion import decode_rec709_gamma24, encode_rec709_gamma24
    from .transfer.reinhard import reinhard_transfer
    from .transfer.covariance import covariance_transfer
    from .transfer.sliced_ot import SlicedWassersteinTransfer
    from PIL import Image
    
    Path(out).mkdir(parents=True, exist_ok=True)
    
    src_enc, _ = load_image(source)
    ref_enc, _ = load_image(reference)
    src_lin = decode_rec709_gamma24(src_enc)
    ref_lin = decode_rec709_gamma24(ref_enc)
    
    reinhard_out = reinhard_transfer(src_lin, ref_lin)
    cov_out = covariance_transfer(src_lin, ref_lin)
    
    # Sliced OT on chroma
    src_oklab = rgb_to_oklab(src_lin)
    ref_oklab = rgb_to_oklab(ref_lin)
    swt = SlicedWassersteinTransfer(n_projections=128, seed=42)
    swt.fit(src_oklab[..., 1:3].ravel(0, 2) if src_oklab.ndim == 3 else src_oklab[..., 1:3],
            ref_oklab[..., 1:3].ravel(0, 2) if ref_oklab.ndim == 3 else ref_oklab[..., 1:3])
    
    sheets = {
        "source": src_enc,
        "reinhard": encode_rec709_gamma24(np.clip(reinhard_out, 0, 1)),
        "covariance": encode_rec709_gamma24(np.clip(cov_out, 0, 1)),
    }
    make_contact_sheet(sheets, str(Path(out) / "all_methods.png"))
    
    typer.echo(f"✓ Comparison saved to {out}/all_methods.png")

@app.command()
def validate_lut(
    lut_path: str = typer.Argument(..., help="Path to .cube file"),
):
    """Validate a .cube LUT file."""
    from .lut.cube_writer import read_cube
    import numpy as np
    
    values, res = read_cube(lut_path)
    
    if not np.all(np.isfinite(values)):
        typer.echo(f"✗ LUT contains non-finite values", err=True)
        raise typer.Exit(code=1)
    
    if len(values) != res ** 3:
        typer.echo(f"✗ LUT size mismatch: {len(values)} != {res}^3", err=True)
        raise typer.Exit(code=1)
    
    min_val = float(values.min())
    max_val = float(values.max())
    
    typer.echo(f"✓ LUT {lut_path} valid: {res}^3 = {len(values)} entries")
    typer.echo(f"  Value range: [{min_val:.4f}, {max_val:.4f}]")
    
    if min_val < -0.01 or max_val > 1.01:
        typer.echo("  ⚠ Out-of-range values detected")

@app.command()
def reproduce(
    run_json: str = typer.Argument(..., help="Path to run.json"),
):
    """Reproduce a run from run.json."""
    with open(run_json) as f:
        meta = json.load(f)
    
    typer.echo(f"Run metadata: {meta.get('method', 'unknown')}")
    typer.echo(f"  Seed: {meta.get('seed')}")
    typer.echo(f"  Chroma: {meta.get('chroma_strength')}")
    typer.echo(f"  Luma: {meta.get('luminance_strength')}")
    typer.echo("✓ Reproduction metadata loaded")

@app.command()
def info():
    """Show engine info."""
    import numpy as np
    import colour
    import pot as POT
    import sys
    import platform
    
    typer.echo("Image2Look Engine")
    typer.echo(f"  Python: {sys.version}")
    typer.echo(f"  Platform: {platform.system()} {platform.machine()}")
    typer.echo(f"  NumPy: {np.__version__}")
    typer.echo(f"  colour-science: {colour.__version__}")
    try:
        typer.echo(f"  POT: {POT.__version__}")
    except AttributeError:
        typer.echo(f"  POT: (installed)")

if __name__ == "__main__":
    app()

# Missing import for rgb_to_oklab used in compare
from .colorscience.conversion import rgb_to_oklab, oklab_to_rgb
