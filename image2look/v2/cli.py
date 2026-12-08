"""V2 CLI: image2params estimate / validate / inspect / reproduce."""
import typer
import json
from pathlib import Path
from typing import Optional

app = typer.Typer(name="image2params", help="Image2Params V2 — Grading Parameter Estimator")

@app.command()
def estimate(
    source: str = typer.Option(..., help="Source frame image path"),
    reference: str = typer.Option(..., help="Reference image path"),
    source_space: str = typer.Option("rec709-gamma24", help="Source colour space"),
    reference_space: str = typer.Option("auto", help="Reference colour space"),
    optimizer: str = typer.Option("adam", help="adam | lbfgs"),
    max_iterations: int = typer.Option(150, help="Max optimization iterations"),
    output: str = typer.Option("output/cinematic_reference", help="Output directory"),
):
    """Run full parameter estimation pipeline."""
    from image2look.v2.pipeline_v2 import run_v2_pipeline
    
    result = run_v2_pipeline(
        source_path=source,
        reference_path=reference,
        out_dir=output,
        source_space=source_space,
        reference_space=reference_space,
        optimizer=optimizer,
        max_iterations=max_iterations,
    )
    
    typer.echo(f"✓ Parameter estimation complete → {output}")
    typer.echo(f"  Device: {result['device']}")
    typer.echo(f"  Loss: {result['initial_loss']:.4f} → {result['final_loss']:.4f}")
    typer.echo(f"  Iterations: {result['iterations']}")
    typer.echo(f"  Runtime: {result['runtime_s']}s")
    
    if not Path(output, "grading_parameters.json").exists():
        typer.echo("✗ validation failed: grading_parameters.json missing", err=True)
        raise typer.Exit(code=1)

@app.command()
def validate(
    output_dir: str = typer.Argument(..., help="Output directory"),
):
    """Validate an output directory."""
    p = Path(output_dir)
    required = [
        "grading_parameters.json",
        "node_parameters.json",
        "parameter_schema.json",
        "resolve_mapping.json",
        "solver_report.json",
        "input_manifest.json",
        "run.json",
    ]
    
    missing = [f for f in required if not (p / f).exists()]
    
    if missing:
        typer.echo(f"✗ Missing: {missing}", err=True)
        raise typer.Exit(code=1)
    
    # Check no LUT files
    lut_files = list(p.glob("*.cube")) + list(p.glob("*.lut"))
    if lut_files:
        typer.echo(f"✗ LUT files found (should not exist): {lut_files}", err=True)
        raise typer.Exit(code=1)
    
    # Check grading parameters
    gp = json.loads((p / "grading_parameters.json").read_text())
    for group in ["primaries", "color_wheels", "luma_curve_5pt", "six_vector_hsl"]:
        if group not in gp:
            typer.echo(f"✗ Missing group: {group}", err=True)
            raise typer.Exit(code=1)
    
    typer.echo(f"✓ {output_dir} is valid (7 files, no LUTs)")

@app.command()
def inspect(
    output_dir: str = typer.Argument(..., help="Output directory"),
):
    """Show summary of an output directory."""
    p = Path(output_dir)
    gp_path = p / "grading_parameters.json"
    sr_path = p / "solver_report.json"
    
    if not gp_path.exists():
        typer.echo("✗ grading_parameters.json not found", err=True)
        raise typer.Exit(code=1)
    
    gp = json.loads(gp_path.read_text())
    sr = json.loads(sr_path.read_text()) if sr_path.exists() else {}
    
    typer.echo(f"Image2Params v2 — {output_dir}")
    typer.echo(f"  Method: {gp.get('engine_version', 'unknown')}")
    typer.echo(f"  Grading space: {gp.get('grading_space', 'unknown')}")
    typer.echo("")
    typer.echo("  Primaries:")
    for k, v in gp.get("primaries", {}).items():
        typer.echo(f"    {k}: {v}")
    typer.echo("")
    if sr:
        typer.echo("  Solver:")
        typer.echo(f"    Loss: {sr.get('initial_loss')} → {sr.get('final_loss')}")
        typer.echo(f"    Iterations: {sr.get('iterations')}, Converged: {sr.get('converged')}")
        typer.echo(f"    Device: {sr.get('device')}, Runtime: {sr.get('runtime_s')}s")
    typer.echo("")
    typer.echo(f"  Files: {[f.name for f in p.iterdir() if f.is_file()]}")

@app.command()
def reproduce(
    run_json_path: str = typer.Argument(..., help="Path to run.json"),
):
    """Reproduce a previous run from its run.json."""
    p = Path(run_json_path)
    if not p.exists():
        typer.echo(f"✗ {run_json_path} not found", err=True)
        raise typer.Exit(code=1)
    
    meta = json.loads(p.read_text())
    typer.echo(f"Run metadata: {meta.get('method', 'unknown')}")
    typer.echo(f"  Device: {meta.get('device')}")
    typer.echo(f"  Iterations: {meta.get('iterations')}")
    typer.echo(f"  Pass A params: {meta.get('pass_a_params', {})}")
    typer.echo("✓ Reproduction metadata loaded")

if __name__ == "__main__":
    app()
