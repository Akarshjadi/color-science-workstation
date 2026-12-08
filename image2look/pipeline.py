"""Main pipeline: build, compare, validate."""
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

from .io.image_loader import load_image, compute_hash
from .colorscience.conversion import (
    decode_rec709_gamma24, encode_rec709_gamma24,
    rgb_to_oklab, oklab_to_rgb,
)
from .transfer.reinhard import reinhard_transfer
from .transfer.covariance import covariance_transfer
from .transfer.sliced_ot import SlicedWassersteinTransfer
from .transfer.conditional_ot import ConditionalSlicedOT
from .transfer.strength import blend_strength
from .transfer.mapping import TransformModel
from .lut.lattice import generate_lattice, evaluate_lut_on_lattice
from .lut.cube_writer import write_cube, read_cube
from .lut.interpolation import LUTInterpolator
from .preview.renderer import make_contact_sheet, make_side_by_side
from .preview.diagnostics import clipping_stats, gamut_violation_stats
from .benchmark.metrics import delta_e_stats, lut_fidelity_error, neutral_drift_check
import colour

def run_build(source_path: str, reference_path: str,
              out_dir: str,
              method: str = "conditional-sot",
              chroma_strength: float = 0.55,
              luminance_strength: float = 0.10,
              n_tonal_regions: int = 8,
              n_projections: int = 256,
              seed: int = 42,
              lut_resolutions: list = None) -> dict:
    """Full build pipeline. Returns run metadata dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    if lut_resolutions is None:
        lut_resolutions = [33, 65]
    
    # 1. Load images
    src_enc, src_prof = load_image(source_path)
    ref_enc, ref_prof = load_image(reference_path)
    
    # 2. Convert to linear Rec.709
    src_lin = decode_rec709_gamma24(src_enc)
    ref_lin = decode_rec709_gamma24(ref_enc)
    
    # 3. Convert to OKLab
    src_oklab = rgb_to_oklab(src_lin)
    ref_oklab = rgb_to_oklab(ref_lin)
    
    # 4. Compute hashes
    src_hash = compute_hash(source_path)
    ref_hash = compute_hash(reference_path)
    
    # 5. Run algorithm
    if method == "conditional-sot":
        csot = ConditionalSlicedOT(
            n_tonal_regions=n_tonal_regions,
            n_projections=n_projections,
            seed=seed,
        )
        csot.fit(src_oklab, ref_oklab)
        
        # Apply chroma transfer
        transferred_oklab = csot.transform(src_oklab)
        
        # Apply strength blending (chroma only)
        orig_chroma = src_oklab[..., 1:3]
        new_chroma = transferred_oklab[..., 1:3]
        blended_chroma = (1 - chroma_strength) * orig_chroma + chroma_strength * new_chroma
        transferred_oklab[..., 1:3] = blended_chroma
        
        # Luminance transfer (quantile-based)
        if luminance_strength > 0:
            from .colorscience.luminance import quantile_luminance_transfer
            l_s = src_oklab[..., 0].ravel()
            l_r = ref_oklab[..., 0].ravel()
            transferred_l = quantile_luminance_transfer(l_s, l_r, lambda_luma=luminance_strength)
            transferred_oklab[..., 0] = transferred_l.reshape(src_oklab[..., 0].shape)
        
        # Neutral protection
        if True:
            # Reduce chroma transfer for near-neutral pixels
            chroma_mag = np.hypot(src_oklab[..., 1], src_oklab[..., 2])
            neutral_mask = chroma_mag < 0.02
            transferred_oklab[..., 1:3][neutral_mask] = src_oklab[..., 1:3][neutral_mask]
        
        # Gamut compression
        from .colorscience.gamut_mapping import gamut_compress_oklab
        transferred_oklab = gamut_compress_oklab(transferred_oklab, max_chroma=0.45)
        
        # Convert back to linear RGB
        transferred_lin = oklab_to_rgb(transferred_oklab)
        transferred_lin = np.clip(transferred_lin, 0.0, 1.0)
        
        # Encode to Rec.709 Gamma 2.4
        transferred_enc = encode_rec709_gamma24(transferred_lin)
        
        # Save model
        model = TransformModel(
            method=method,
            chroma_strength=chroma_strength,
            luminance_strength=luminance_strength,
            n_tonal_regions=n_tonal_regions,
            n_projections=n_projections,
            seed=seed,
            source_hash=src_hash,
            reference_hash=ref_hash,
            source_space="rec709-gamma24",
            reference_space=src_prof.get("profile_name", "sRGB (assumed)"),
            created=datetime.now().isoformat(),
            input_shapes={"source": src_enc.shape, "reference": ref_enc.shape},
        )
        # Store directions from the fitted regions
        if csot.region_transfers:
            # Use directions from first region transfer that exists
            for rt in csot.region_transfers:
                if rt is not None and rt.directions is not None:
                    model.directions = rt.directions
                    break
            model.region_knots = [
                rt.mappings if rt else None for rt in csot.region_transfers
            ]
            model.region_luma_bounds = csot.region_luma_bounds.tolist() if csot.region_luma_bounds is not None else None
        
        model.to_npz(str(out / "transform_model.npz"))
    
    elif method == "reinhard":
        transferred_lin = reinhard_transfer(src_lin, ref_lin, chroma_strength=chroma_strength)
        transferred_enc = encode_rec709_gamma24(np.clip(transferred_lin, 0, 1))
        model = None
    
    elif method == "covariance":
        transferred_lin = covariance_transfer(src_lin, ref_lin, chroma_strength=chroma_strength)
        transferred_enc = encode_rec709_gamma24(np.clip(transferred_lin, 0, 1))
        model = None
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # 6. Generate LUTs
    lut_paths = []
    for res in lut_resolutions:
        # Build a LUT by evaluating the transform on a lattice
        # For conditional-sot, we bake the LUT from the transform
        if model is not None:
            # Use the transform to evaluate the lattice
            lattice = generate_lattice(res)
            
            # Convert lattice from encoded to OKLab, apply transform, back to encoded
            def lut_transform(lut_rgb_enc):
                lin = decode_rec709_gamma24(lut_rgb_enc)
                oklab = rgb_to_oklab(lin)
                # Apply the same chroma/luma transfer
                # For LUT baking, use the csot model
                transferred = csot.transform(oklab)
                # Blend
                oc = oklab[..., 1:3]
                nc = transferred[..., 1:3]
                bc = (1 - chroma_strength) * oc + chroma_strength * nc
                transferred[..., 1:3] = bc
                # Luma
                if luminance_strength > 0:
                    tl = quantile_luminance_transfer(
                        oklab[..., 0].ravel(),
                        ref_oklab[..., 0].ravel(),
                        lambda_luma=luminance_strength
                    )
                    transferred[..., 0] = tl.reshape(oklab[..., 0].shape)
                # Gamut
                transferred = gamut_compress_oklab(transferred, max_chroma=0.45)
                out_lin = oklab_to_rgb(transferred)
                return encode_rec709_gamma24(np.clip(out_lin, 0, 1))
            
            lut_values = evaluate_lut_on_lattice(lut_transform, lattice)
            lut_path = str(out / f"look_{res}.cube")
            write_cube(lut_path, lut_values, res)
            lut_paths.append(lut_path)
    
    # 7. Generate previews
    # Subtle / balanced / strong variants
    variants = {
        "subtle": 0.35,
        "balanced": 0.55,
        "strong": 0.75,
    }
    
    preview_paths = {}
    for name, strength in variants.items():
        # Re-run with this strength
        if method == "conditional-sot":
            t_oklab = csot.transform(src_oklab)
            oc = src_oklab[..., 1:3]
            nc = t_oklab[..., 1:3]
            bc = (1 - strength) * oc + strength * nc
            t_oklab[..., 1:3] = bc
            if luminance_strength > 0:
                tl = quantile_luminance_transfer(
                    src_oklab[..., 0].ravel(),
                    ref_oklab[..., 0].ravel(),
                    lambda_luma=luminance_strength
                )
                t_oklab[..., 0] = tl.reshape(src_oklab[..., 0].shape)
            t_oklab = gamut_compress_oklab(t_oklab, max_chroma=0.45)
            t_lin = oklab_to_rgb(t_oklab)
            t_enc = encode_rec709_gamma24(np.clip(t_lin, 0, 1))
        else:
            t_enc = transferred_enc
        
        preview_path = str(out / f"preview_{name}.png")
        _save_image(t_enc, preview_path)
        preview_paths[name] = preview_path
    
    # Comparison side-by-side
    comp_path = str(out / "comparison.png")
    make_side_by_side(src_enc, transferred_enc, "Source", "Graded (balanced)", comp_path)
    
    # Contact sheet
    sheet_path = str(out / "contact_sheet.png")
    make_contact_sheet({
        "source": src_enc,
        "reinhard": _method_reinhard_enc(src_enc, ref_enc),
        "covariance": _method_covariance_enc(src_enc, ref_enc),
        "conditional_sot": transferred_enc,
        "subtle": _preview_variant_enc(src_enc, ref_enc, 0.35),
        "balanced": _preview_variant_enc(src_enc, ref_enc, 0.55),
        "strong": _preview_variant_enc(src_enc, ref_enc, 0.75),
    }, sheet_path, cols=3)
    
    # 8. Diagnostics
    diag = {
        "source_clipping": clipping_stats(src_lin),
        "transferred_clipping": clipping_stats(np.clip(transferred_lin, 0, 1)),
        "gamut_violations": gamut_violation_stats(transferred_lin),
    }
    
    # 9. Metrics
    metrics = {
        "delta_e_source_transferred": delta_e_stats(src_enc, transferred_enc),
        "neutral_drift": neutral_drift_check(transferred_enc),
    }
    
    # 10. run.json
    run_meta = {
        "method": method,
        "seed": seed,
        "chroma_strength": chroma_strength,
        "luminance_strength": luminance_strength,
        "n_tonal_regions": n_tonal_regions,
        "n_projections": n_projections,
        "lut_resolutions": lut_resolutions,
        "source_hash": src_hash,
        "reference_hash": ref_hash,
        "source_profile": src_prof,
        "reference_profile": ref_prof,
        "diagnostics": diag,
        "metrics": metrics,
        "lut_paths": lut_paths,
        "preview_paths": preview_paths,
        "timestamp": datetime.now().isoformat(),
    }
    
    if model is not None:
        model.to_run_json(str(out / "run.json"), 
                         lut_settings={"resolutions": lut_resolutions},
                         package_versions={
                             "numpy": np.__version__,
                             "colour": colour.__version__,
                         })
    
    # analysis.json
    with open(out / "analysis.json", "w") as f:
        json.dump(run_meta, f, indent=2, default=str)
    
    # run_report.md
    _write_report(out / "run_report.md", run_meta, model)
    
    return run_meta

def _save_image(rgb_enc: np.ndarray, path: str) -> None:
    from PIL import Image
    img = (np.clip(rgb_enc, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img).save(path)

def _method_reinhard_enc(src_enc, ref_enc):
    src_lin = decode_rec709_gamma24(src_enc)
    ref_lin = decode_rec709_gamma24(ref_enc)
    out = reinhard_transfer(src_lin, ref_lin)
    return encode_rec709_gamma24(np.clip(out, 0, 1))

def _method_covariance_enc(src_enc, ref_enc):
    src_lin = decode_rec709_gamma24(src_enc)
    ref_lin = decode_rec709_gamma24(ref_enc)
    out = covariance_transfer(src_lin, ref_lin)
    return encode_rec709_gamma24(np.clip(out, 0, 1))

def _preview_variant_enc(src_enc, ref_enc, strength):
    from .colorscience.luminance import quantile_luminance_transfer
    from .colorscience.gamut_mapping import gamut_compress_oklab
    src_lin = decode_rec709_gamma24(src_enc)
    ref_lin = decode_rec709_gamma24(ref_enc)
    src_oklab = rgb_to_oklab(src_lin)
    ref_oklab = rgb_to_oklab(ref_lin)
    
    csot = ConditionalSlicedOT()
    csot.fit(src_oklab, ref_oklab)
    t = csot.transform(src_oklab)
    oc = src_oklab[..., 1:3]
    nc = t[..., 1:3]
    t[..., 1:3] = (1 - strength) * oc + strength * nc
    t = gamut_compress_oklab(t, max_chroma=0.45)
    out_lin = oklab_to_rgb(t)
    return encode_rec709_gamma24(np.clip(out_lin, 0, 1))

def _write_report(path: Path, meta: dict, model: Optional[TransformModel]) -> None:
    lines = [
        "# Image2Look Run Report",
        "",
        f"**Method:** {meta['method']}",
        f"**Chroma strength:** {meta['chroma_strength']}",
        f"**Luminance strength:** {meta['luminance_strength']}",
        f"**Seed:** {meta['seed']}",
        f"**Source:** {meta['source_hash'][:16]}...",
        f"**Reference:** {meta['reference_hash'][:16]}...",
        "",
        "## Metrics",
        "",
        f"- Mean Delta E 2000: {meta['metrics']['delta_e_source_transferred']['mean']:.3f}",
        f"- P95 Delta E 2000: {meta['metrics']['delta_e_source_transferred']['p95']:.3f}",
        f"- Max Delta E 2000: {meta['metrics']['delta_e_source_transferred']['max']:.3f}",
        f"- Neutral drift (max chroma): {meta['metrics']['neutral_drift'].get('max_chroma', 'n/a')}",
        "",
        "## Diagnostics",
        "",
        f"- Gamut violations: {meta['diagnostics']['gamut_violations']['violation_fraction']:.4f} fraction",
        "",
        "## LUT Files",
        "",
    ]
    for p in meta.get("lut_paths", []):
        lines.append(f"- `{p}`")
    lines.append("")
    lines.append("## Preview Files")
    lines.append("")
    for name, p in meta.get("preview_paths", {}).items():
        lines.append(f"- `{name}`: `{p}`")
    
    with open(path, "w") as f:
        f.write("\n".join(lines))
