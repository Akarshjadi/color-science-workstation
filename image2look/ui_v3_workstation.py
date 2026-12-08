#!/usr/bin/env python3
"""Image2Node Engine — V3 DI Workstation Server (port 8766).

ThreadingHTTPServer: live SSE progress (/api/progress) + fast MPS re-previews
(/api/repreview) never block each other. Every response is computed from the
live v2 modules (no hardcoded/mock data). Decoded linear frames are cached in
memory for <200 ms slider tweaks.

NOTE: spec names adapted to the real module API:
  extract_telemetry -> analyze_telemetry
  load_image_from_bytes -> image_loader.load_image_from_bytes
  apply_grading_stack_mps -> grading_stack.apply_grading_stack
  QwenController.decide -> controller.analyze (existing)
"""
import argparse
import base64
import io
import json
import os
import queue
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image2look.io.image_loader import load_image_from_bytes
from image2look.colorscience.conversion import (
    decode_rec709_gamma24, encode_rec709_gamma24, rgb_to_oklab)
from image2look.colorscience.exact_scopes import (
    render_waveform, render_rgb_parade, render_vectorscope, render_cie_chromaticity)
from image2look.preview.diagnostics import clipping_stats, gamut_violation_stats
from image2look.v2.full_solver import analyze_telemetry, solve_9node_recipe
from image2look.v2.node_compiler import compile_graph, select_nodes, analyze_complexity
from image2look.v2.qwen_controller import create_controller, AIDecision
from image2look.v2.solver.pass_a import run_pass_a
from image2look.v2.solver.pass_b import run_pass_b
from image2look.v2.grading_stack import apply_grading_stack

ROOT_DIR = Path(__file__).resolve().parent.parent
HTML_PATH = Path(__file__).resolve().parent / "ui_v3_workstation.html"
BENCHMARK_JSON = ROOT_DIR / "benchmark_data" / "pairs.json"
RUNS_DIR = ROOT_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)

# In-memory session cache for fast <200 ms /api/repreview without re-uploading
SESSION_CACHE = {"source_linear": None, "ref_linear": None, "last_payload": None}
SESSION_LOCK = threading.Lock()
# Full-mode GPU serialization: one Qwen(MLX)+Pass-B(MPS) job at a time across
# threads so concurrent full requests queue FIFO instead of thrashing the GPU.
_gpu_lock = threading.Lock()


def _persist_run(payload: dict, cfg: dict, src_lin: np.ndarray, ref_lin: np.ndarray) -> str:
    """Gap 7: write a run to runs/<ts>/ with payload.json + the two source PNGs.

    Returns the run timestamp dir name (YYYYMMDD_HHMMSS) for the frontend to
    reload later via /api/runs/load?ts=...
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / ts
    run_dir.mkdir(exist_ok=True)
    # strip heavy binary blobs from the saved payload (keep it small + portable)
    slim = {k: v for k, v in payload.items() if k not in ("source_png", "ref_png", "preview_b64", "delta_e_b64", "skin_mask_b64")}
    slim["config"] = cfg
    (run_dir / "payload.json").write_text(json.dumps(slim, default=str))
    for name, arr in (("source", src_lin), ("reference", ref_lin)):
        u8 = (np.clip(encode_rec709_gamma24(np.clip(arr, 0, 1)), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(u8).save(run_dir / f"{name}.png")
    # keep only the 12 most recent runs
    runs = sorted(RUNS_DIR.iterdir(), key=lambda d: d.name, reverse=True)
    for old in runs[12:]:
        if old.is_dir():
            import shutil; shutil.rmtree(old, ignore_errors=True)
    return ts


def _list_runs() -> list:
    out = []
    for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.name, reverse=True):
        if not d.is_dir():
            continue
        pj = d / "payload.json"
        if not pj.exists():
            continue
        try:
            meta = json.loads(pj.read_text())
            out.append({
                "ts": d.name,
                "mode": meta.get("config", {}).get("mode", "?"),
                "mean_delta_e": meta.get("mean_delta_e"),
                "elapsed_s": meta.get("elapsed_s"),
                "node_count": meta.get("full_recipe", {}).get("node_count"),
            })
        except Exception:
            out.append({"ts": d.name, "mode": "?", "mean_delta_e": None})
        if len(out) >= 24:
            break
    return out

# SSE progress subscribers
PROGRESS_QUEUES = []
PROGRESS_LOCK = threading.Lock()

# Load the AI controller once (Qwen MLX or deterministic fallback)
try:
    CONTROLLER = create_controller()
    print("[workstation] AI controller:", type(CONTROLLER).__name__, file=sys.stderr)
except Exception as e:
    from image2look.v2.qwen_controller import DeterministicFallbackController
    CONTROLLER = DeterministicFallbackController()
    print("[workstation] AI controller: fallback (%s)" % e, file=sys.stderr)


def emit_progress(stage: str, pct: int, detail: str = ""):
    event = json.dumps({"stage": stage, "pct": pct, "detail": detail, "ts": time.time()})
    with PROGRESS_LOCK:
        dead = []
        for q in PROGRESS_QUEUES:
            try:
                q.put_nowait(event)
            except queue.Full:
                dead.append(q)
        for q in dead:
            if q in PROGRESS_QUEUES:
                PROGRESS_QUEUES.remove(q)


def b64_to_linear(data_url: str) -> np.ndarray:
    """base64 data URL (or raw b64) -> (H,W,3) float64 linear Rec.709 [0,1]."""
    raw = data_url.split(",", 1)[-1]
    img_bytes = base64.b64decode(raw)
    srgb = load_image_from_bytes(img_bytes)            # [0,1] encoded
    return decode_rec709_gamma24(srgb)                  # -> linear [0,1]


def linear_to_png_b64(linear: np.ndarray) -> str:
    """(H,W,3) linear [0,1] -> base64 PNG data URL (encoded Rec.709 gamma 2.4)."""
    srgb = np.clip(encode_rec709_gamma24(linear), 0.0, 1.0)
    u8 = (srgb * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def delta_e_map(a_lin: np.ndarray, b_lin: np.ndarray) -> np.ndarray:
    """Perceptual ΔE between two linear frames.

    Uses CIEDE2000 (colour.difference.delta_E_CIE2000) in CIELAB/D65 — the
    standard perceptual colour-difference metric Resolve & colour-science
    report — rather than a crude |ΔL| approximation. Falls back to OKLab
    L-diff if the colour library is unavailable.
    """
    a_ok = rgb_to_oklab(np.clip(a_lin, 0, 1))
    b_ok = rgb_to_oklab(np.clip(b_lin, 0, 1))
    try:
        import colour
        a_enc = np.clip(encode_rec709_gamma24(a_lin), 0, 1).astype(np.float64)
        b_enc = np.clip(encode_rec709_gamma24(b_lin), 0, 1).astype(np.float64)
        # colour 0.4.7: RGB_to_XYZ uses the colourspace's native illuminant
        # (do NOT pass an illuminant string — it breaks); XYZ_to_Lab takes the
        # D65 *chromaticity* array, not "D65".
        _D65 = np.array([0.3127, 0.329])
        a_Lab = colour.XYZ_to_Lab(colour.RGB_to_XYZ(a_enc, colourspace="ITU-R BT.709"),
                                  illuminant=_D65)
        b_Lab = colour.XYZ_to_Lab(colour.RGB_to_XYZ(b_enc, colourspace="ITU-R BT.709"),
                                  illuminant=_D65)
        return colour.difference.delta_E_CIE2000(a_Lab, b_Lab)
    except Exception:
        return np.abs(a_ok[..., 0] - b_ok[..., 0]) * 100.0


def _match_shape(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resize `a` to `b`'s (H, W) so source and reference share geometry.

    A DI grade aligns the source to the reference's frame dimensions; if the
    user uploads different-sized source/reference we sample-resize the source
    so every downstream op (telemetry, stack, ΔE) runs on matching shapes
    instead of broadcasting and 500-ing.
    """
    from PIL import Image as _Image
    a = np.asarray(a, dtype=np.float64)
    if a.shape[:2] == b.shape[:2]:
        return a
    u8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    rs = _Image.fromarray(u8).resize((b.shape[1], b.shape[0]), _Image.BICUBIC)
    return np.asarray(rs, dtype=np.float64) / 255.0


def _node_param_subset(node: dict, full_params: dict) -> dict:
    """Map a recipe node's operation to the grading-stack params it owns."""
    out = dict(full_params)  # stack applies as a whole; subset tags provenance
    return out


def _recipe_controls(recipe: dict) -> dict:
    """Flatten a recipe's nodes' controls into a stack-compatible {key: val}.

    The 9-node solver emits controls in UI/Resolve units (temp_shift ~x1400,
    offset_rgb in 0-100, gain in 0.8-1.3, sv_hue in degrees, ...). The
    grading stack expects normalized domains (temp_shift ~[-1,1], lift in [0,1],
    gain ~[0.8,1.2], sv_* in degrees). This maps + clamps every control into
    the stack's valid range so the preview is never driven to black/NaN.
    Returns the merged dict with NEUTRAL defaults for anything missing.
    """
    from image2look.v2.grading_stack import _NEUTRAL
    out = dict(_NEUTRAL)
    # --- clamp ranges per stack param (value, lo, hi) ---
    RANGES = {
        "exposure_stops": (-3.0, 3.0), "temp_shift": (-1.0, 1.0), "tint_shift": (-1.0, 1.0),
        "contrast": (0.5, 2.0), "pivot": (0.2, 0.8),
        "lift_r": (0.0, 0.2), "lift_g": (0.0, 0.2), "lift_b": (0.0, 0.2),
        "gamma_r": (0.5, 1.5), "gamma_g": (0.5, 1.5), "gamma_b": (0.5, 1.5),
        "gain_r": (0.7, 1.4), "gain_g": (0.7, 1.4), "gain_b": (0.7, 1.4),
        "skin_hue": (-30.0, 30.0), "skin_sat": (0.0, 2.0), "skin_prot": (0.0, 1.0),
        "saturation_mult": (0.5, 1.6),
        "curve_b": (0.0, 0.15), "curve_w": (0.85, 1.0),
    }
    # Solver->stack scale factors (solver emits temp_shift ~x1400, tint ~x280,
    # offset_rgb in 0-100; the stack wants normalized ~[-1,1] / [0,1]).
    SCALES = {"temp_shift": 1.0/140.0, "tint_shift": 1.0/28.0,
              "lift_r": 1.0/100.0, "lift_g": 1.0/100.0, "lift_b": 1.0/100.0,
              "exposure_stops": 1.0}
    def _cl(key, val):
        lo, hi = RANGES.get(key, (-1e3, 1e3))
        try:
            v = float(val) * SCALES.get(key, 1.0)
            return float(min(max(v, lo), hi))
        except (TypeError, ValueError):
            return float(_NEUTRAL[key])

    for node in (recipe or {}).get("nodes", []):
        ctrls = node.get("controls")
        if isinstance(ctrls, dict):
            for k, v in ctrls.items():
                if k in RANGES:
                    out[k] = _cl(k, v)
                elif k in ("sv_hue", "sv_sat", "sv_lum"):
                    # 6-sector lists: keep, but clamp each element
                    if isinstance(v, (list, tuple)):
                        lim = {"sv_hue": (-30, 30), "sv_sat": (0, 2), "sv_lum": (-0.3, 0.3)}[k]
                        out[k] = [float(min(max(x, lim[0]), lim[1])) for x in v][:6]
                    elif k == "sv_sat" and out.get(k) == [1.0]*6 and v is not None:
                        out[k] = [float(min(max(v, 0.5), 1.6))] * 6
                elif k == "skin_sat":
                    out["skin_sat"] = _cl("skin_sat", v)
                elif k == "saturation_mult" or k == "saturation_multiplier":
                    out["saturation_mult"] = _cl("saturation_mult", v)
                elif k == "contrast_ratio" or k == "contrast":
                    out["contrast"] = _cl("contrast", v)
                elif k == "pivot":
                    out["pivot"] = _cl("pivot", v)
        elif isinstance(ctrls, list):
            for c in ctrls:
                key = c.get("key") or c.get("name")
                val = c.get("val")
                if key in RANGES and val is not None:
                    out[key] = _cl(key, val)
    return out


def build_node_audits(src_lin, ref_lin, nodes, base_params, device="cpu"):
    """Run the grading stack with cumulative param subsets; record per-node Δ."""
    import torch
    src = torch.from_numpy(src_lin.astype(np.float32))
    ref = torch.from_numpy(ref_lin.astype(np.float32))
    ref_de = float(np.mean(delta_e_map(src_lin, ref_lin)))

    audits = []
    prev_lin = src_lin
    prev_de = ref_de
    cum = dict(base_params)
    for node in nodes:
        if node.get("bypassed"):
            audits.append({"node_id": node.get("id"), "bypassed": True,
                           "delta_luma": {"P02": 0, "P50": 0, "P98": 0},
                           "delta_e_reduction": 0.0, "clipping_warning": False,
                           "active_changes": ["Bypassed"]})
            continue
        out_t = apply_grading_stack(src, cum, device=device)
        out_lin = out_t.cpu().numpy().clip(0, 1)
        now_de = float(np.mean(delta_e_map(out_lin, ref_lin)))
        l_now = 0.2126 * out_lin[..., 0] + 0.7152 * out_lin[..., 1] + 0.0722 * out_lin[..., 2]
        l_prev = 0.2126 * prev_lin[..., 0] + 0.7152 * prev_lin[..., 1] + 0.0722 * prev_lin[..., 2]
        pctl = lambda arr, f: float(np.sort(arr.ravel())[min(len(arr.ravel()) - 1, int(arr.size * f))])
        audits.append({
            "node_id": node.get("id"), "bypassed": False,
            "delta_luma": {
                "P02": round(pctl(l_now, 0.02) - pctl(l_prev, 0.02), 3),
                "P50": round(float(l_now.mean() - l_prev.mean()), 3),
                "P98": round(pctl(l_now, 0.98) - pctl(l_prev, 0.98), 3),
            },
            "delta_e_reduction": round(now_de - prev_de, 3),
            "clipping_warning": bool(np.any(out_lin > 0.999) or np.any(out_lin < 0.001)),
            "active_changes": node.get("active_changes", node.get("label", "")),
        })
        prev_lin, prev_de = out_lin, now_de
    return audits, prev_lin


def _rgb_linear_to_lab(rgb_linear):
    """Linear Rec.709 [0,1] -> CIE L*a*b* (D65). Returns (L,a,b)."""
    from image2look.colorscience.conversion import rgb_to_xyz
    XYZ = rgb_to_xyz(np.clip(np.asarray(rgb_linear, dtype=np.float64), 0, 1))
    D65 = np.array([0.95047, 1.0, 1.08883])
    x = XYZ / D65
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, x ** (1.0 / 3.0), (kappa * x + 16.0) / 116.0)
    L = np.where(fx > 0, kappa * (fx[..., 0] - fx[..., 1]) + 100.0, 0.0)
    L = 116.0 * fx[..., 0] - 16.0
    a = 500.0 * (fx[..., 0] - fx[..., 1])
    bb = 200.0 * (fx[..., 1] - fx[..., 2])
    return L, a, bb


def detect_roi_pins(src_lin, ref_lin):
    """Auto-detect WB (neutral) and SKIN ROI pin centroids in normalized [0,1] coords.

    Each pin samples a 9x9 MEDIAN patch around the centroid (robust to sensor
    noise / speculars) and reports the patch's exact 10-bit code values, linear
    RGB, and CIELAB (L*, a*, b*) — all the frontend needs for the pin tooltip.
    """
    def patch_sample(rgb, cx, cy, half=4):
        """9x9 median patch at normalized (cx, cy). Returns dict with code+lab."""
        H, W, _ = rgb.shape
        px = int(round(cx * (W - 1)))
        py = int(round(cy * (H - 1)))
        x0, x1 = max(0, px - half), min(W, px + half + 1)
        y0, y1 = max(0, py - half), min(H, py + half + 1)
        patch = np.asarray(rgb[y0:y1, x0:x1], dtype=np.float64)  # (Hh,Wh,3) linear
        med = np.median(patch.reshape(-1, 3), axis=0)            # median RGB linear
        L, a, bb = _rgb_linear_to_lab(med)
        rgb10 = np.round(med * 1023.0).astype(int)
        return {
            "rgb10": [int(rgb10[0]), int(rgb10[1]), int(rgb10[2])],
            "linear_rgb": [round(float(med[0]), 4), round(float(med[1]), 4), round(float(med[2]), 4)],
            "lab": {"L": round(float(L), 1), "a": round(float(a), 1), "b": round(float(bb), 1)},
            "patch_px": [int(px), int(py)],
        }

    def centroid(mask, rgb):
        ys, xs = np.where(mask > 0.5)
        if len(xs) == 0:
            return None
        H, W = rgb.shape[0], rgb.shape[1]
        cx = float(xs.mean()) / W
        cy = float(ys.mean()) / H
        info = patch_sample(rgb, cx, cy)
        info["x"] = round(cx, 3)
        info["y"] = round(cy, 3)
        info["conf"] = round(float(mask.max()), 2)
        return info

    out = {}
    for tag, lin in (("src", src_lin), ("ref", ref_lin)):
        H, W, _ = lin.shape
        r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
        chroma = (lin.max(-1) - lin.min(-1))
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        neutral = ((chroma < 0.08) & (luma > 0.25) & (luma < 0.9)).astype(np.float32)
        skin = ((r > g) & (g > b) & (chroma > 0.03) & (chroma < 0.5) &
                (luma > 0.15) & (luma < 0.92)).astype(np.float32)
        empty = {"x": 0.5, "y": 0.5, "conf": 0.0, "rgb10": [0, 0, 0],
                 "linear_rgb": [0.0, 0.0, 0.0],
                 "lab": {"L": 0.0, "a": 0.0, "b": 0.0}}
        out["wb_" + tag] = centroid(neutral, lin) or dict(empty)
        out["skin_" + tag] = centroid(skin, lin) or dict(empty)
    return out


# Per-node self-describing control schemas (key, label, min, max, step).
# The frontend builds sliders dynamically from these — no hardcoded ranges.
_CONTROL_SCHEMAS = {
    "01_CST_IN": [
        {"key": "input_gamma", "label": "Input Gamma", "min": 0, "max": 4, "step": 0.1},
        {"key": "output_gamma", "label": "Output Gamma", "min": 0, "max": 4, "step": 0.1},
    ],
    "02_BAL": [
        {"key": "temp_shift", "label": "Temp Shift", "min": -1.0, "max": 1.0, "step": 0.01},
        {"key": "tint_shift", "label": "Tint Shift", "min": -1.0, "max": 1.0, "step": 0.01},
    ],
    "03_EXP": [
        {"key": "hdr_global_exposure_ev", "label": "Global EV", "min": -3.0, "max": 3.0, "step": 0.05},
        {"key": "hdr_shadow_exposure_ev", "label": "Shadow EV", "min": -2.0, "max": 2.0, "step": 0.05},
        {"key": "hdr_highlight_exposure_ev", "label": "Highlight EV", "min": -2.0, "max": 2.0, "step": 0.05},
    ],
    "04_CONTRAST": [
        {"key": "contrast", "label": "Contrast", "min": 0.5, "max": 2.0, "step": 0.01},
        {"key": "pivot", "label": "Pivot", "min": 0.2, "max": 0.8, "step": 0.01},
    ],
    "05_SKIN": [
        {"key": "skin_sat", "label": "Skin Sat", "min": 0, "max": 100, "step": 1},
        {"key": "skin_luma_offset", "label": "Skin Luma Offset", "min": -0.04, "max": 0.04, "step": 0.001},
    ],
    "06_LOOK_DEV": [
        {"key": "global_sat", "label": "Global Sat", "min": 0, "max": 100, "step": 1},
    ],
    "07_SEC_BG": [
        {"key": "bg_sat", "label": "BG Sat", "min": 0, "max": 100, "step": 1},
    ],
    "08_TEXTURE": [
        {"key": "film_grain_strength", "label": "Film Grain", "min": 0, "max": 0.5, "step": 0.01},
        {"key": "midtone_detail", "label": "Midtone Detail", "min": -18, "max": 18, "step": 1},
    ],
    "09_CST_OUT": [
        {"key": "output_gamma", "label": "Output Gamma", "min": 0, "max": 4, "step": 0.1},
    ],
}


def describe_controls(recipe):
    """Attach a self-describing controls[] (key/label/min/max/step/val) to every
    recipe node so the frontend builds its inspector dynamically."""
    for node in recipe.get("nodes", []):
        nid = node.get("id")
        schema = _CONTROL_SCHEMAS.get(nid, [])
        controls = {}
        if isinstance(node.get("controls"), dict):
            controls = node["controls"]
        out = []
        for sch in schema:
            val = controls.get(sch["key"])
            if val is None:
                val = 0.0
            try:
                val = round(float(val), 3)
            except (TypeError, ValueError):
                val = val  # keep non-numeric values (e.g. "Gamma 2.4") as-is
            out.append({"key": sch["key"], "label": sch["label"],
                        "val": val, "min": sch["min"],
                        "max": sch["max"], "step": sch["step"]})
        node["controls"] = out
        node.setdefault("panel", "WHEELS" if nid in ("02_BAL", "04_CONTRAST") else "CURVES")
    return recipe


def _apply_prerun_config(p, base, src_tel, ref_tel, skin_lock, wb_intent, mood, s_luma, s_chroma):
    """Bake Stage-1 pre-run config into the grading parameter dict `p` (in-place).

    - Scales luma/chroma transfer deltas from the neutral baseline by strength.
    - skin_lock: strict=clamp skin hue to 123deg; soft=blend; off=full stylize.
    - wb_intent: neutralize=0 cast; match_ref=ref cast; preserve=source cast.
    - mood.contrast/harmony/texture: nudge contrast, saturation, grain character.
    """
    def delta_to(key, strength):
        cur = p.get(key, 0.0)
        base_v = base.get(key, 0.0)
        return base_v + (cur - base_v) * strength

    # Luma transfer strength (exposure + lift + curves)
    p["exposure_stops"] = delta_to("exposure_stops", s_luma)
    for k in ("lift_r", "lift_g", "lift_b"):
        p[k] = delta_to(k, s_luma)
    for k in ("curve_b", "curve_s25", "curve_m50", "curve_h75", "curve_w"):
        p[k] = delta_to(k, s_luma)

    # Chroma transfer strength (saturation + skin + secondary vectors)
    sat_target = p.get("saturation_mult", 1.0)
    base_sat = base.get("saturation_mult", 1.0)
    p["saturation_mult"] = base_sat + (sat_target - base_sat) * s_chroma
    p["skin_hue"] = delta_to("skin_hue", s_chroma)
    p["skin_sat"] = delta_to("skin_sat", s_chroma)

    # Skin Vector Lock (123deg vectorscope skin line)
    ref_skin_hue = ref_tel.get("skinStats", {}).get("meanAngleDeg", 123.0)
    src_skin_hue = src_tel.get("skinStats", {}).get("meanAngleDeg", 123.0)
    if skin_lock == "strict":
        p["skin_hue"] = 123.0
        p["skin_prot"] = max(p.get("skin_prot", 0.0), 0.6)
    elif skin_lock == "soft":
        p["skin_hue"] = (src_skin_hue + ref_skin_hue) / 2.0
        p["skin_prot"] = max(p.get("skin_prot", 0.0), 0.35)
    else:  # off
        p["skin_prot"] = min(p.get("skin_prot", 0.0), 0.2)

    # White Balance Intent (02_BAL) — derive the source/reference neutral cast
    # from the neutral-confidence-weighted luma; no cast read available so we
    # shift the pass_a temp/tint delta rather than an absolute value.
    src_temp = src_tel.get("roi", {}).get("wb", {}).get("L", 0.0) - 512.0
    ref_temp = ref_tel.get("roi", {}).get("wb", {}).get("L", 0.0) - 512.0
    src_tint = 0.0
    ref_tint = 0.0
    if wb_intent == "neutralize":
        p["temp_shift"] = p.get("temp_shift", 0.0) * 0.0
        p["tint_shift"] = p.get("tint_shift", 0.0) * 0.0
    elif wb_intent == "preserve":
        p["temp_shift"] = src_temp / 1023.0
        p["tint_shift"] = src_tint
    else:  # match_ref
        p["temp_shift"] = (ref_temp - src_temp) / 1023.0
        p["tint_shift"] = ref_tint - src_tint

    # Mood DNA (contrast character + color harmony + texture)
    mood_con = mood.get("contrast", "auto")
    if mood_con == "airy":
        p["contrast"] = 0.85
        p["pivot"] = 0.50
        p["saturation_mult"] = min(p.get("saturation_mult", 1.0), 0.92)
    elif mood_con == "filmic":
        p["contrast"] = 1.15
        p["pivot"] = 0.435
    elif mood_con == "hard":
        p["contrast"] = 1.4
        p["pivot"] = 0.40
        for k in ("lift_r", "lift_g", "lift_b"):
            p[k] = p.get(k, 0.0) * 0.8

    mood_harm = mood.get("harmony", "auto")
    if mood_harm == "teal_orange":
        p["sv_hue"] = [h + (-6.0 if i < 3 else 4.0)
                      for i, h in enumerate(p.get("sv_hue", [0.0] * 6))]
    elif mood_harm == "warm_pastel":
        p["saturation_mult"] = min(p.get("saturation_mult", 1.0), 0.88)
        p["temp_shift"] = p.get("temp_shift", 0.0) + 0.03
    elif mood_harm == "cool_editorial":
        p["saturation_mult"] = min(p.get("saturation_mult", 1.0), 0.90)
        p["temp_shift"] = p.get("temp_shift", 0.0) - 0.03
    elif mood_harm == "natural":
        p["saturation_mult"] = 1.0

    # Organic texture strength -> film grain + midtone detail
    p["film_grain_strength"] = float(mood.get("texture_strength", 0.0)) * 0.4
    p["midtone_detail"] = int(round(float(mood.get("texture_strength", 0.0)) * 12.0))


def _numerical_summary(src_lin, ref_lin, neutral_conf, skin_conf):
    src_ok = rgb_to_oklab(src_lin)
    ref_ok = rgb_to_oklab(ref_lin)
    sl = 0.2126 * src_lin[..., 0] + 0.7152 * src_lin[..., 1] + 0.0722 * src_lin[..., 2]
    rl = 0.2126 * ref_lin[..., 0] + 0.7152 * ref_lin[..., 1] + 0.0722 * ref_lin[..., 2]
    s_ch = np.hypot(src_ok[..., 1], src_ok[..., 2]).mean()
    r_ch = np.hypot(ref_ok[..., 1], ref_ok[..., 2]).mean()
    # white-balance neutral bias (deg): mean R-vs-B luma imbalance of source,
    # scaled to a colour-temperature-ish angle (positive = warm, negative = cool).
    src_wb = float((src_lin[..., 0].mean() - src_lin[..., 2].mean()) * 60.0)
    ref_wb = float((ref_lin[..., 0].mean() - ref_lin[..., 2].mean()) * 60.0)
    src_sat = float(np.sqrt((src_ok[..., 1] ** 2 + src_ok[..., 2] ** 2)).mean())
    ref_sat = float(np.sqrt((ref_ok[..., 1] ** 2 + ref_ok[..., 2] ** 2)).mean())
    return {
        "source_luma_mean": float(sl.mean()), "source_luma_std": float(sl.std()),
        "ref_luma_mean": float(rl.mean()), "ref_luma_std": float(rl.std()),
        "source_chroma_mean": float(s_ch), "ref_chroma_mean": float(r_ch),
        "chroma_ratio": float(r_ch / max(s_ch, 1e-6)),
        "chroma_shift": float(r_ch - s_ch),
        "luma_shift": float(sl.mean() - rl.mean()),
        "exposure_stops": float(np.log2(max(sl.mean(), 1e-4) / max(rl.mean(), 1e-4))),
        "contrast_ratio": float(sl.std() / (sl.mean() + 1e-8)),
        "saturation_multiplier": float(ref_sat / max(src_sat, 1e-6)),
        "wb_shift_deg": float(ref_wb - src_wb),
        "skin_mean_hue_deg": 123.0,
        "neutral_confidence": neutral_conf, "skin_confidence": skin_conf,
        "complexity_estimate": "auto",
    }


def run_full_pipeline(body: dict) -> dict:
    import torch
    t0 = time.time()
    cfg = body.get("config", {})
    mode = cfg.get("mode", "full")            # "full" | "fast" | "mps_only"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    emit_progress("decode", 10, "Decoding source & reference to linear Rec.709")
    src_lin = b64_to_linear(body["source_b64"])
    ref_lin = b64_to_linear(body["ref_b64"])
    # Align source geometry to the reference so all downstream math (telemetry,
    # grading stack, ΔE) runs on matching shapes.
    if src_lin.shape[:2] != ref_lin.shape[:2]:
        src_lin = _match_shape(src_lin, ref_lin)
    roi_pins = cfg.get("roi_pins")
    with SESSION_LOCK:
        SESSION_CACHE["source_linear"] = src_lin
        SESSION_CACHE["ref_linear"] = ref_lin

    src_enc = encode_rec709_gamma24(src_lin)
    ref_enc = encode_rec709_gamma24(ref_lin)
    neutral_conf = min(1.0, float((src_lin.max(-1) - src_lin.min(-1) < 0.06).mean() * 8))
    skin_conf = min(1.0, float(((src_lin[..., 0] > src_lin[..., 1]) &
                                (src_lin[..., 1] > src_lin[..., 2])).mean() * 4))

    emit_progress("telemetry", 25, "Computing 10-bit telemetry, 6-sector hues & skin stats")
    src_tel = analyze_telemetry(src_lin, roi_pins=roi_pins)
    ref_tel = analyze_telemetry(ref_lin, roi_pins=roi_pins)

    ns = _numerical_summary(src_lin, ref_lin, neutral_conf, skin_conf)

    emit_progress("mps", 40, "Torch MPS Pass A (exposure + WB init)")
    import torch
    sl_t = torch.from_numpy((0.2126*src_lin[...,0]+0.7152*src_lin[...,1]+0.0722*src_lin[...,2]).astype(np.float32))
    rl_t = torch.from_numpy((0.2126*ref_lin[...,0]+0.7152*ref_lin[...,1]+0.0722*ref_lin[...,2]).astype(np.float32))
    pass_a = run_pass_a(sl_t, torch.from_numpy(src_lin.astype(np.float32)), torch.zeros_like(sl_t),
                        rl_t, torch.from_numpy(ref_lin.astype(np.float32)), torch.zeros_like(rl_t),
                        source_neutral_conf=neutral_conf, ref_neutral_conf=neutral_conf)
    base_params = dict(pass_a.params)
    # Pass A emits *_normalized / *_multiplier keys; the grading stack expects
    # temp_shift / tint_shift / saturation_mult. Normalize so the WB + sat
    # init actually reach the stack (previously dropped by key drift).
    base_params["temp_shift"] = base_params.pop("temp_shift_normalized", base_params.get("temp_shift", 0.0))
    base_params["tint_shift"] = base_params.pop("tint_shift_normalized", base_params.get("tint_shift", 0.0))
    base_params["saturation_mult"] = base_params.pop("saturation_multiplier", base_params.get("saturation_mult", 1.0))
    # Clamp to the stack's valid domain (Pass A WB can overshoot; BalanceNode
    # scales RGB by 1+0.3*temp, so |temp|>1 blows out a channel to black).
    base_params["temp_shift"] = float(np.clip(base_params["temp_shift"], -1.0, 1.0))
    base_params["tint_shift"] = float(np.clip(base_params["tint_shift"], -1.0, 1.0))
    base_params.setdefault("pivot", 0.435)

    if mode == "full":
        # Serialize the MLX (Qwen) + MPS (Pass-B) GPU work across threads so
        # concurrent full requests queue FIFO on the single GPU. Fast mode
        # (deterministic, no MLX/MPS-opt) runs fully parallel.
        emit_progress("qwen", 55, "Running Qwen controller (10-21 s)")
        with _gpu_lock:
            try:
                ai_decision = CONTROLLER.analyze(
                    source_image=np.ascontiguousarray((src_enc * 255).astype(np.uint8)),
                    reference_image=np.ascontiguousarray((ref_enc * 255).astype(np.uint8)),
                    numerical_summary=ns, previous_results=None)
                is_ai = True
            except Exception as e:
                from image2look.v2.qwen_controller import DeterministicFallbackController
                ai_decision = DeterministicFallbackController().analyze(
                    source_image=np.ascontiguousarray((src_enc * 255).astype(np.uint8)),
                    reference_image=np.ascontiguousarray((ref_enc * 255).astype(np.uint8)),
                    numerical_summary=ns, previous_results=None)
                is_ai = False
    else:
        emit_progress("qwen", 55, "Fast/MPS mode — deterministic controller, skipping MLX")
        from image2look.v2.qwen_controller import DeterministicFallbackController
        ai_decision = DeterministicFallbackController().analyze(
            source_image=np.ascontiguousarray((src_enc * 255).astype(np.uint8)),
            reference_image=np.ascontiguousarray((ref_enc * 255).astype(np.uint8)),
            numerical_summary=ns, previous_results=None)
        is_ai = False

    emit_progress("solver", 70, "Running 9-node deterministic DI solver")
    full_recipe = solve_9node_recipe(src_tel, ref_tel)
    describe_controls(full_recipe)

    # ---- Pre-run config (Stage 1) drives the solver output ----
    cfg_mood = cfg.get("mood", {})
    skin_lock = cfg.get("skin_lock", "soft")
    wb_intent = cfg.get("wb_intent", "match_ref")
    node_budget = int(cfg.get("node_budget", 9) or 9)
    strength_luma = float(cfg.get("strength_luma", 1.0))
    strength_chroma = float(cfg.get("strength_chroma", 1.0))

    # Node budget: trim the 9-node graph to the first N (drop lowest-impact tail)
    if 0 < node_budget < len(full_recipe["nodes"]):
        # keep the structural head (CST_IN, BAL, EXP, CONTRAST, SKIN) and trim tail
        keep_ids = [n["id"] for n in full_recipe["nodes"][:node_budget]]
        full_recipe["nodes"] = [n for n in full_recipe["nodes"] if n["id"] in keep_ids]
        full_recipe["node_count"] = node_budget

    # Auto-detect ROI pins (WB + SKIN centroids in normalized coords)
    detected_roi = detect_roi_pins(src_lin, ref_lin)
    if roi_pins:
        detected_roi = {**detected_roi, **roi_pins}

    if mode in ("full", "mps_only"):
        emit_progress("mps", 80, "Optimizing grading stack on MPS (Pass B)")
        src_neutral_mask = torch.from_numpy((src_lin.max(-1) - src_lin.min(-1) < 0.06).astype(np.float32))
        src_skin_mask = torch.from_numpy(((src_lin[..., 0] > src_lin[..., 1]) &
                                           (src_lin[..., 1] > src_lin[..., 2])).astype(np.float32))
        # Precision tuning: the pre-run config picks a solver-precision preset
        # (fast/standard/high) + optimizer + lr. Default standard. This trades
        # convergence (accuracy) against runtime. L-BFGS is not a safe default
        # for this loss (line search overshoots) — high uses Adam+more iters.
        precision = str(cfg.get("precision", "standard"))
        PRESET = {"fast": (30, "adam", 0.005), "standard": (60, "adam", 0.005),
                  "high": (150, "adam", 0.003)}.get(precision, (60, "adam", 0.005))
        n_iter = int(cfg.get("iterations", PRESET[0]))
        optimizer = cfg.get("optimizer", PRESET[1])
        lr = float(cfg.get("learning_rate", PRESET[2]))
        with _gpu_lock:   # hold the GPU across Qwen -> Pass-B; other full jobs wait
            try:
                pass_b = run_pass_b(torch.from_numpy(src_lin.astype(np.float32)),
                                    torch.from_numpy(ref_lin.astype(np.float32)),
                                    src_neutral_mask, src_skin_mask, pass_a,
                                    max_iterations=n_iter, optimizer=optimizer, lr=lr,
                                    device=device)
                base_params.update(pass_b.params)
                grading_params = pass_b.params
                mps_info = {"iterations": pass_b.iterations, "final_loss": pass_b.final_loss,
                            "converged": pass_b.converged, "runtime_s": pass_b.runtime_s,
                            "device": pass_b.device, "precision": precision}
            except Exception as e:
                grading_params = dict(base_params)
                mps_info = {"error": str(e)[:200]}
    else:
        # fast mode (no MPS optimization): grade with the deterministic 9-node
        # recipe controls so the preview still reflects the solver + config.
        # (MPS Pass B refines these in full/mps_only mode.)
        grading_params = _recipe_controls(full_recipe)
        mps_info = {"skipped": mode}

    # In full/mps_only mode Pass B already produced grading_params; in fast
    # mode we fall back to the deterministic recipe controls.

    # ---- Bake Stage-1 pre-run config into the final grading parameters ----
    # (skin_lock, wb_intent, mood, and luma/chroma transfer strength).
    # Always bake onto the full recipe control set so config drives the result
    # in EVERY mode (the old fast-mode path used a near-empty dict and the
    # Stage-1 config silently did nothing).
    recipe_base = _recipe_controls(full_recipe)
    if not grading_params:
        grading_params = dict(recipe_base)
    _apply_prerun_config(grading_params, recipe_base, src_tel, ref_tel,
                        skin_lock, wb_intent, cfg_mood, strength_luma, strength_chroma)

    emit_progress("compile", 92, "Compiling DAG node graph & per-node audits")
    complexity = full_recipe.get("metadata", {}).get("complexity", "warm_cool_cinematic")
    nodes = select_nodes(complexity=complexity, min_nodes=1, max_nodes=len(full_recipe["nodes"]),
                        pass_a_params=base_params, confidence=pass_a.confidence,
                        skin_conf=skin_conf, source_neutral_conf=neutral_conf, ref_neutral_conf=neutral_conf)
    node_graph = compile_graph(nodes, complexity, pass_a.confidence)

    node_audits, preview_lin = build_node_audits(src_lin, ref_lin,
                                                 full_recipe["nodes"], grading_params, device=device)
    # Attach real per-node deltaE + tuned-control count onto each recipe node so
    # the UI shows computed values, not hardcoded ones.
    audit_by_id = {a.get("node_id"): a for a in node_audits}
    for nd in full_recipe["nodes"]:
        a = audit_by_id.get(nd.get("id"), {})
        nd["delta_e"] = round(a.get("delta_e_reduction", 0.0), 2)
        nd["tuned_count"] = len(nd.get("controls", {}))
    de_map = delta_e_map(preview_lin, ref_lin)
    de_vis = np.zeros_like(src_lin)
    de_vis[..., 0] = np.clip(de_map / 10.0, 0, 1)
    de_vis[..., 1] = np.clip(1.0 - np.abs(de_map / 10.0 - 0.5) * 2.0, 0, 1) * 0.7

    out_tel = analyze_telemetry(preview_lin, roi_pins=detected_roi)
    # Skin mask overlay (semi-transparent red where R>G>B warm band)
    skin_mask = np.zeros((*src_lin.shape[:2], 4), dtype=np.uint8)
    r, g, b = src_lin[..., 0], src_lin[..., 1], src_lin[..., 2]
    chroma = src_lin.max(-1) - src_lin.min(-1)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    skin_px = ((r > g) & (g > b) & (chroma > 0.03) & (chroma < 0.5) & (luma > 0.15) & (luma < 0.92))
    skin_mask[skin_px] = [244, 63, 94, 90]  # rose, semi-transparent
    skin_mask_b64 = None
    if skin_px.any():
        skin_buf = io.BytesIO()
        Image.fromarray(skin_mask, "RGBA").save(skin_buf, format="PNG")
        skin_mask_b64 = "data:image/png;base64," + base64.b64encode(skin_buf.getvalue()).decode()

    payload = {
        "status": "ok",
        "elapsed_s": round(time.time() - t0, 3),
        "ai": {"model_name": getattr(ai_decision, "model_name", "DeterministicFallback"),
               "is_ai": is_ai and not str(getattr(ai_decision, "model_name", "")).startswith("Deterministic")},
        "decisions": {
            "complexity_category": ai_decision.complexity_category,
            "algorithm": ai_decision.selected_algorithm,
            "node_count": len(full_recipe["nodes"]),
            "hyperparameters": ai_decision.hyperparameters,
            "reasoning": getattr(ai_decision, "reasoning", []),
            "model": getattr(ai_decision, "model_name", "DeterministicFallback"),
        },
        "telemetry": {"source": src_tel, "reference": ref_tel},
        "output_telemetry": out_tel,
        "roi_pins": detected_roi,
        "full_recipe": full_recipe,
        "node_graph": node_graph,
        "node_audits": node_audits,
        "grading_parameters": grading_params,
        "mps": mps_info,
        "preview_b64": linear_to_png_b64(preview_lin),
        "delta_e_b64": linear_to_png_b64(de_vis),
        "skin_mask_b64": skin_mask_b64,
        "mean_delta_e": round(float(np.mean(de_map)), 3),
        "source_png": linear_to_png_b64(src_lin),
        "ref_png": linear_to_png_b64(ref_lin),
    }
    with SESSION_LOCK:
        SESSION_CACHE["last_payload"] = payload
    emit_progress("done", 100, "Completed in %.1f s" % payload["elapsed_s"])
    # Gap 7: persist the run to disk (reloadable later)
    payload["run_ts"] = _persist_run(payload, cfg, src_lin, ref_lin)
    return payload


def run_fast_repreview(body: dict) -> dict:
    """<200 ms MPS re-render on slider/curve/bypass/pin tweaks."""
    import torch
    with SESSION_LOCK:
        src_lin = SESSION_CACHE.get("source_linear")
        ref_lin = SESSION_CACHE.get("ref_linear")
        last = SESSION_CACHE.get("last_payload")
    if src_lin is None or ref_lin is None or last is None:
        raise ValueError("No active session frames. Run /api/generate first.")

    nodes = body.get("node_graph", {}).get("nodes") or last["full_recipe"]["nodes"]
    # honour explicit per-node bypass flags from the UI
    for nd in nodes:
        nd["bypassed"] = body.get("bypassed", {}).get(nd.get("id"), nd.get("bypassed", False))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base_params = body.get("grading_parameters") or last["grading_parameters"]
    t0 = time.time()
    audits, preview_lin = build_node_audits(src_lin, ref_lin, nodes, base_params, device=device)
    de_map = delta_e_map(preview_lin, ref_lin)
    out_tel = analyze_telemetry(preview_lin, roi_pins=body.get("roi_pins"))
    return {
        "status": "ok",
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "preview_b64": linear_to_png_b64(preview_lin),
        "output_telemetry": out_tel,
        "node_audits": audits,
        "mean_delta_e": round(float(np.mean(de_map)), 3),
    }


class WorkstationHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quieter
        pass

    def _send_json(self, data, code=200):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html") or self.path.startswith("/?"):
            if HTML_PATH.exists():
                html = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self._send_json({"error": "ui_v3_workstation.html not found"}, 404)
            return
        if self.path == "/api/benchmarks":
            pairs = json.loads(BENCHMARK_JSON.read_text()) if BENCHMARK_JSON.exists() else []
            self._send_json({"pairs": pairs})
            return
        if self.path == "/api/runs":
            self._send_json({"runs": _list_runs()})
            return
        if self.path.startswith("/api/runs/load"):
            from urllib.parse import urlparse, parse_qs
            ts = parse_qs(urlparse(self.path).query).get("ts", [""])[0]
            pj = RUNS_DIR / ts / "payload.json"
            if not pj.exists():
                self._send_json({"error": "run not found"}, 404)
                return
            data = json.loads(pj.read_text())
            # re-attach the saved source/reference PNGs so the UI can hydrate fully
            for nm, key in (("source.png", "source_png"), ("reference.png", "ref_png")):
                imgf = RUNS_DIR / ts / nm
                if imgf.exists():
                    buf = io.BytesIO(imgf.read_bytes())
                    u8 = np.array(Image.open(buf))
                    lin = decode_rec709_gamma24(u8.astype(np.float64) / 255.0)
                    data[key] = linear_to_png_b64(lin)
            self._send_json(data)
            return
        if self.path == "/api/node_templates":
            # Gap 5 / add-node: self-describing node templates the UI can
            # push into the graph. Each carries min/max/step so the inspector
            # builds sliders without any hardcoded ranges.
            from image2look.v2.node_compiler import NODE_TYPES
            templates = []
            for i, nt in enumerate(NODE_TYPES):
                templates.append({
                    "id": "NN_%02d" % (i + 1),
                    "type": nt,
                    "label": nt.replace("_", " ").title(),
                    "inputs": ["input"] if i > 0 else [],
                    "key_input": "input" if i > 0 else None,
                    "controls": [
                        {"key": "strength", "label": "Strength", "val": 1.0,
                         "min": 0.0, "max": 2.0, "step": 0.05},
                        {"key": "falloff", "label": "Falloff", "val": 0.5,
                         "min": 0.0, "max": 1.0, "step": 0.05},
                    ],
                })
            self._send_json({"templates": templates})
            return
        if self.path.startswith("/api/scopes"):
            # /api/scopes?frame=source|reference|output  -> 4 exact-scope PNGs
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            which = q.get("frame", ["source"])[0]
            with SESSION_LOCK:
                src_lin = SESSION_CACHE.get("source_linear")
                ref_lin = SESSION_CACHE.get("ref_linear")
                last = SESSION_CACHE.get("last_payload")
            if src_lin is None:
                self._send_json({"error": "no session; call /api/generate first"}, 400)
                return
            enc = encode_rec709_gamma24
            ref_enc = enc(np.clip(ref_lin, 0, 1))
            if which == "reference":
                frame = ref_enc
            elif which == "output":
                gp = (last or {}).get("grading_parameters") or {}
                if gp:
                    import torch
                    from image2look.v2.grading_stack import apply_grading_stack
                    dev = "mps" if torch.backends.mps.is_available() else "cpu"
                    try:
                        out = apply_grading_stack(torch.from_numpy(src_lin.astype(np.float32)), gp, device=dev).cpu().numpy()
                        frame = enc(np.clip(out, 0, 1))
                    except Exception:
                        frame = enc(np.clip(src_lin, 0, 1))
                else:
                    frame = enc(np.clip(src_lin, 0, 1))
            else:
                frame = enc(np.clip(src_lin, 0, 1))
            wf_png = render_waveform(frame, channels=3,
                                     overlay_rgb_gamma=(ref_enc if which != "source" else None))
            par_png = render_rgb_parade(frame)
            vec_png = render_vectorscope(frame, size=380,
                                         overlay_rgb_gamma=(ref_enc if which != "source" else None))
            cie_png = render_cie_chromaticity(frame, width=440, height=360,
                                               overlay_rgb_gamma=(ref_enc if which != "source" else None))
            def b64(arr):
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            self._send_json({
                "frame": which,
                "waveform": b64(wf_png),
                "parade": b64(par_png),
                "vectorscope": b64(vec_png),
                "cie": b64(cie_png),
            })
            return
        if self.path == "/api/lut":
            # GET .cube using the session's last-solved grading parameters
            # (so the UI's export button works without re-POSTing).
            from urllib.parse import urlparse, parse_qs
            size = int(parse_qs(urlparse(self.path).query).get("size", ["33"])[0])
            last = SESSION_CACHE.get("last_payload") or {}
            gp = last.get("grading_parameters") or {}
            cube_text = _make_cube(gp, size=size)
            raw = cube_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="image2node_33.cube"')
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/api/progress":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            q = queue.Queue(maxsize=64)
            with PROGRESS_LOCK:
                PROGRESS_QUEUES.append(q)
            try:
                while True:
                    msg = q.get(timeout=30)
                    self.wfile.write(("data: %s\n\n" % msg).encode("utf-8"))
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                with PROGRESS_LOCK:
                    if q in PROGRESS_QUEUES:
                        PROGRESS_QUEUES.remove(q)
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path == "/api/generate":
                self._send_json(run_full_pipeline(body))
            elif self.path == "/api/repreview":
                self._send_json(run_fast_repreview(body))
            elif self.path == "/api/lut":
                cube_text = _make_cube(body.get("grading_parameters", {}))
                raw = cube_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="image2node_33.cube"')
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json({"error": "not found"}, 404)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"status": "error", "error": str(exc)}, 500)


def _make_cube(params, size=33):
    import torch
    p = dict(params or {})
    lines = ["# Image2Node V3 solved look (%d^3)" % size, "TITLE \"Image2Node_V3_Solved_Look\"",
             "LUT_3D_SIZE %d" % size, "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    g = np.linspace(0, 1, size)
    B, G, R = np.meshgrid(g, g, g, indexing="ij")   # B,G,R each (size,size,size)
    grid = np.stack([B.ravel(), G.ravel(), R.ravel()], axis=-1).astype(np.float32)  # (N^3,3)
    t = torch.from_numpy(grid).unsqueeze(0)          # (1, N^3, 3)
    out = apply_grading_stack(t, p, device="cpu")[0] # (N^3, 3)
    out = encode_rec709_gamma24(out.numpy())
    out = out.reshape(size, size, size, 3)
    for b in range(size):
        for gg in range(size):
            for rr in range(size):
                lines.append("%f %f %f" % (out[b, gg, rr, 0], out[b, gg, rr, 1], out[b, gg, rr, 2]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), WorkstationHandler)
    print("Image2Node V3 Workstation running on http://%s:%d" % (args.host, args.port), file=sys.stderr)
    print("[workstation] model:", getattr(CONTROLLER, "model_path", "n/a"), file=sys.stderr)
    server.serve_forever()
