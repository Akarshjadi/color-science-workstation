# tests/test_pipeline.py
import pytest

def test_build_pipeline_smoke():
    """Smoke test: run build on synthetic pair, check outputs exist."""
    from pathlib import Path
    import json
    from image2look.benchmark.experiment_runner import generate_synthetic_test_images
    from image2look.pipeline import run_build
    
    pairs = generate_synthetic_test_images("/tmp/bench_smoke")
    src = pairs["daylight"]["source"]
    ref = pairs["daylight"]["reference"]
    
    result = run_build(src, ref, "/tmp/bench_smoke_out", method="conditional-sot")
    
    out = Path("/tmp/bench_smoke_out")
    assert (out / "look_33.cube").exists()
    assert (out / "look_65.cube").exists()
    assert (out / "transform_model.npz").exists()
    assert (out / "run.json").exists()
    assert (out / "preview_balanced.png").exists()
    assert (out / "comparison.png").exists()
    print("Pipeline smoke test passed")
