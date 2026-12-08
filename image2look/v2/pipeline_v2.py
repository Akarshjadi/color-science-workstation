"""V2 Pipeline: full parameter estimation from source + reference."""
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from PIL import Image

from image2look.io.image_loader import load_image, compute_hash
from image2look.colorscience.conversion import decode_rec709_gamma24, encode_rec709_gamma24

def _load_as_tensor(path: str, source_space: str = "rec709-gamma24") -> torch.Tensor:
    """Load image as linear Rec.709 tensor (H, W, 3)."""
    arr, _ = load_image(path)
    if source_space == "rec709-gamma24":
        linear = decode_rec709_gamma24(arr)
    else:
        # For other spaces, treat as Rec.709 (documented limitation)
        linear = arr
    return torch.from_numpy(linear.astype(np.float32))

def _detect_device() -> str:
    """Detect best available device."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"

def run_v2_pipeline(
    source_path: str,
    reference_path: str,
    out_dir: str,
    source_space: str = "rec709-gamma24",
    reference_space: str = "auto",
    optimizer: str = "adam",
    max_iterations: int = 150,
) -> dict:
    """Full V2 parameter estimation pipeline."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    device = _detect_device()
    
    # --- Load images ---
    src_tensor = _load_as_tensor(source_path, source_space)
    ref_tensor = _load_as_tensor(reference_path, reference_space)
    
    # Resize reference to match source if needed
    if src_tensor.shape[:2] != ref_tensor.shape[:2]:
        ref_tensor = torch.nn.functional.interpolate(
            ref_tensor.unsqueeze(0).permute(0, 3, 1, 2),
            size=src_tensor.shape[:2],
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1).squeeze(0)
    
    src_np = src_tensor.numpy()
    ref_np = ref_tensor.numpy()
    
    # --- Compute hashes ---
    src_hash = compute_hash(source_path)
    ref_hash = compute_hash(reference_path)
    
    # --- Feature extraction ---
    from image2look.v2.feature_extractor.neutral_detection import detect_neutrals
    from image2look.v2.feature_extractor.skin_detection import detect_skin
    from image2look.colorscience.conversion import rgb_to_oklab
    
    # OKLab for chroma/hue
    src_oklab = rgb_to_oklab(src_tensor.numpy())
    ref_oklab = rgb_to_oklab(ref_tensor.numpy())
    
    src_chroma_tensor = torch.from_numpy(
        np.hypot(src_oklab[..., 1], src_oklab[..., 2]).astype(np.float32)
    )
    ref_chroma_tensor = torch.from_numpy(
        np.hypot(ref_oklab[..., 1], ref_oklab[..., 2]).astype(np.float32)
    )
    
    src_neutral = detect_neutrals(
        torch.zeros_like(src_chroma_tensor),  # placeholder hue
        src_chroma_tensor,
        chroma_threshold=0.05,
    )
    ref_neutral = detect_neutrals(
        torch.zeros_like(ref_chroma_tensor),
        ref_chroma_tensor,
        chroma_threshold=0.05,
    )
    
    src_skin = detect_skin(src_tensor)
    
    # --- PASS A: Analytical initialization ---
    from image2look.v2.solver.pass_a import run_pass_a
    
    src_luma = torch.from_numpy(
        (0.2126 * src_np[..., 0] + 0.7152 * src_np[..., 1] + 0.0722 * src_np[..., 2]).astype(np.float32)
    )
    ref_luma = torch.from_numpy(
        (0.2126 * ref_np[..., 0] + 0.7152 * ref_np[..., 1] + 0.0722 * ref_np[..., 2]).astype(np.float32)
    )
    
    pass_a = run_pass_a(
        source_luma=src_luma,
        source_chroma=src_tensor,
        source_hue=torch.zeros_like(src_luma),
        ref_luma=ref_luma,
        ref_chroma=ref_tensor,
        ref_hue=torch.zeros_like(ref_luma),
        source_neutral_conf=src_neutral.confidence,
        ref_neutral_conf=ref_neutral.confidence,
    )
    
    # --- PASS B: Differentiable optimization ---
    from image2look.v2.solver.pass_b import run_pass_b
    
    pass_b = run_pass_b(
        source_rgb=src_tensor.cpu().detach(),
        reference_rgb=ref_tensor.cpu().detach(),
        source_neutral_mask=src_neutral.mask.cpu().detach(),
        source_skin_mask=src_skin.mask.cpu().detach(),
        pass_a_result=pass_a,
        max_iterations=max_iterations,
        optimizer=optimizer,
        device="cpu",  # force CPU for autograd
    )
    
    # --- Build output files ---
    from image2look.v2.output.writer import (
        write_output,
        build_node_params,
        build_parameter_schema,
        build_resolve_mapping,
    )
    
    # Grading parameters with confidence
    grading_params = {
        "schema_version": "1.0",
        "engine_version": "v2.0",
        "grading_space": "rec709-linear-internal",
        "output_space": "rec709-gamma24",
        "primaries": {
            "exposure_stops": {
                "value": pass_b.params.get("exposure_stops", 0.0),
                "confidence": pass_a.confidence.get("primaries", 0.5),
                "active": True,
            },
            "contrast": {
                "value": pass_b.params.get("contrast", 1.0),
                "confidence": pass_a.confidence.get("luma_curve", 0.5),
                "active": True,
            },
            "pivot": {
                "value": pass_b.params.get("pivot", 0.435),
                "confidence": pass_a.confidence.get("primaries", 0.5),
                "active": True,
            },
            "temp_shift_normalized": {
                "value": pass_b.params.get("temp_shift", 0.0),
                "confidence": min(1.0, src_neutral.confidence),
                "active": src_neutral.confidence > 0.3,
            },
            "tint_shift_normalized": {
                "value": pass_b.params.get("tint_shift", 0.0),
                "confidence": min(1.0, src_neutral.confidence),
                "active": False,
            },
            "saturation_multiplier": {
                "value": pass_b.params.get("saturation_mult", 1.0),
                "confidence": pass_a.confidence.get("color_wheels", 0.5),
                "active": True,
            },
        },
        "color_wheels": {
            "lift_rgb": {
                "value": [pass_b.params.get("lift_r", 0), pass_b.params.get("lift_g", 0), pass_b.params.get("lift_b", 0)],
                "confidence": pass_a.confidence.get("color_wheels", 0.3),
                "active": pass_a.active_mask.get("color_wheels", False),
            },
            "gamma_rgb": {
                "value": [pass_b.params.get("gamma_r", 1.0), pass_b.params.get("gamma_g", 1.0), pass_b.params.get("gamma_b", 1.0)],
                "confidence": pass_a.confidence.get("color_wheels", 0.3),
                "active": pass_a.active_mask.get("color_wheels", False),
            },
            "gain_rgb": {
                "value": [pass_b.params.get("gain_r", 1.0), pass_b.params.get("gain_g", 1.0), pass_b.params.get("gain_b", 1.0)],
                "confidence": pass_a.confidence.get("color_wheels", 0.3),
                "active": pass_a.active_mask.get("color_wheels", False),
            },
        },
        "luma_curve_5pt": {
            "value": [
                pass_b.params.get("curve_b", 0.0),
                pass_b.params.get("curve_s25", 0.25),
                pass_b.params.get("curve_m50", 0.5),
                pass_b.params.get("curve_h75", 0.75),
                pass_b.params.get("curve_w", 1.0),
            ],
            "confidence": pass_a.confidence.get("luma_curve", 0.5),
            "active": pass_a.active_mask.get("luma_curve", True),
            "constraint": "monotonic_non_decreasing",
        },
        "six_vector_hsl": {
            "value": {
                "hue_deg": pass_b.params.get("sv_hue", [0.0]*6),
                "sat_multiplier": pass_b.params.get("sv_sat", [1.0]*6),
                "lum_delta": pass_b.params.get("sv_lum", [0.0]*6),
            },
            "confidence": pass_a.confidence.get("six_vector", 0.3),
            "active": pass_a.active_mask.get("six_vector", False),
        },
        "skin_protection": {
            "value": {
                "skin_hue_shift_deg": pass_b.params.get("skin_hue", 0.0),
                "skin_sat_delta": pass_b.params.get("skin_sat", 0.0),
                "protection_strength": pass_b.params.get("skin_prot", 0.0),
            },
            "confidence": src_skin.confidence,
            "active": src_skin.confidence > 0.4,
            "estimated": src_skin.confidence > 0.4,
        },
    }
    
    node_params = build_node_params(pass_b.params)
    param_schema = build_parameter_schema()
    resolve_map = build_resolve_mapping()
    
    solver_report = {
        "initial_loss": pass_b.initial_loss,
        "final_loss": pass_b.final_loss,
        "iterations": pass_b.iterations,
        "converged": pass_b.converged,
        "optimizer": optimizer,
        "device": device,
        "runtime_s": round(time.time() - t0, 2),
        "pass_a_params": pass_a.params,
        "pass_a_warnings": pass_a.warnings,
        "inactive_parameters": [k for k, v in pass_a.active_mask.items() if not v],
        "ambiguous_parameters": [],
        "conflict_diagnostics": "Not implemented in v2.0",
        "warnings": pass_b.warnings + pass_a.warnings,
    }
    
    input_manifest = {
        "source_hash": src_hash,
        "reference_hash": ref_hash,
        "source_dimensions": list(src_tensor.shape[:2]),
        "reference_dimensions": list(ref_tensor.shape[:2]),
        "source_colour_profile": source_space,
        "reference_icc_profile": "sRGB (assumed)" if reference_space == "auto" else reference_space,
        "camera_identification": None,
        "normalisation": {
            "source_transform": f"decode_{source_space}",
            "reference_transform": "ICC profile → Rec.709",
            "internal_domain": "Rec.709 linear",
        },
    }
    
    run_meta = {
        "method": "v2-differentiable-parameter-estimator",
        "device": device,
        "iterations": pass_b.iterations,
        "optimizer": optimizer,
        "pass_a_params": pass_a.params,
        "final_params": pass_b.params,
        "source_hash": src_hash,
        "reference_hash": ref_hash,
        "timestamp": datetime.now().isoformat(),
    }
    
    write_output(
        str(out),
        grading_params=grading_params,
        node_params=node_params,
        solver_report=solver_report,
        input_manifest=input_manifest,
        resolve_mapping=resolve_map,
        parameter_schema=param_schema,
        run_meta=run_meta,
    )
    
    return {
        "device": device,
        "initial_loss": pass_b.initial_loss,
        "final_loss": pass_b.final_loss,
        "iterations": pass_b.iterations,
        "converged": pass_b.converged,
        "runtime_s": round(time.time() - t0, 2),
        "pass_a_params": pass_a.params,
        "final_params": pass_b.params,
    }
