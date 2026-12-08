"""Full 9-node DI telemetry + deterministic solver (Python port of fullNodeSolver.ts).

Given source/reference decoded linear RGB (HxWx3 float [0,1]), compute:
- 10-bit luma percentiles (P02/P25/P50/P75/P98)
- zone RGB parades (shadows/midtones/highlights)
- 6-sector hue vectors (red/yellow/green/cyan/blue/magenta)
- skin-region stats (123deg vector line)
- micro-texture (Laplacian) score
- differential deltas
- a complete 9-node Resolve recipe with every control populated + confidence

All deterministic, no LLM. The Qwen model can later refine node 05/06/08.
"""
import numpy as np
from typing import Dict, Any, Optional


def _r1(v): return round(float(v), 1)
def _r2(v): return round(float(v), 2)
def _r3(v): return round(float(v), 3)
def _clamp(v, lo, hi): return max(lo, min(hi, float(v)))


def analyze_telemetry(rgb_linear: np.ndarray, roi_pins: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """rgb_linear: HxWx3 float in [0,1]. Returns extended scope metrics.

    roi_pins: optional {"wb": [x01, y01], "skin": [x01, y01]} in normalized [0,1]
    coords. When present, per-pixel RGB at those points (10-bit) is sampled and
    attached under the "roi" key so the UI's ROI pins reflect real values.
    """
    h, w, _ = rgb_linear.shape
    # downscale to ~384 max dim
    scale = min(1.0, 384 / max(h, w))
    nw = max(2, int(w * scale))
    nh = max(2, int(h * scale))
    if (nw, nh) != (w, h):
        # simple downsample by striding
        ys = np.linspace(0, h - 1, nh).astype(int)
        xs = np.linspace(0, w - 1, nw).astype(int)
        rgb = rgb_linear[ys][:, xs]
    else:
        rgb = rgb_linear

    R = rgb[..., 0] * 1023.0
    G = rgb[..., 1] * 1023.0
    B = rgb[..., 2] * 1023.0
    L = 0.2126 * R + 0.7152 * G + 0.0722 * B
    rn, gn, bn = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    count = L.size

    mx = np.maximum(np.maximum(rn, gn), bn)
    mn = np.minimum(np.minimum(rn, gn), bn)
    d = mx - mn
    sat = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0.0)

    # hue (degrees)
    hue = np.zeros_like(sat)
    mask = d > 1e-4
    idx_r = mask & (mx == rn)
    idx_g = mask & (mx == gn)
    idx_b = mask & (mx == bn)
    hue[idx_r] = (((gn[idx_r] - bn[idx_r]) / d[idx_r]) + (np.where(gn[idx_r] < bn[idx_r], 6, 0))) * 60
    hue[idx_g] = (((bn[idx_g] - rn[idx_g]) / d[idx_g]) + 2) * 60
    hue[idx_b] = (((rn[idx_b] - gn[idx_b]) / d[idx_b]) + 4) * 60

    # Skin region: hue 10-40deg, sat 0.14-0.65, luma in mid range
    skin_mask = ((hue >= 10) & (hue <= 40) & (sat >= 0.14) & (sat <= 0.65)
                 & (mx >= 0.22) & (mx <= 0.92))
    if skin_mask.sum() > 0:
        skin_lum = L[skin_mask].mean()
        skin_sat = sat[skin_mask].mean()
        skin_pct = skin_mask.sum() / count * 100
        # vector angle ~123deg reference; approximate from mean hue
        skin_angle = 123.0 + (hue[skin_mask].mean() - 24) * 0.7
    else:
        skin_lum, skin_sat, skin_pct, skin_angle = 540.0, 0.34, 0.0, 123.0

    # 6-sector accumulation
    sectors = {}
    keys = ["red", "yellow", "green", "cyan", "blue", "magenta"]
    sat_mask = sat > 0.08
    for k in keys:
        if k == "red":
            sm = sat_mask & ((hue >= 330) | (hue < 30))
        elif k == "yellow":
            sm = sat_mask & (hue < 90) & (hue >= 30)
        elif k == "green":
            sm = sat_mask & (hue < 150) & (hue >= 90)
        elif k == "cyan":
            sm = sat_mask & (hue < 210) & (hue >= 150)
        elif k == "blue":
            sm = sat_mask & (hue < 270) & (hue >= 210)
        else:
            sm = sat_mask & (hue >= 270)
        n = int(sm.sum())
        if n > 0:
            sectors[k] = {
                "meanHueDeg": _r1(hue[sm].mean()),
                "meanSat": _r3(sat[sm].mean()),
                "meanLuma": _r3((L[sm] / 1023).mean()),
                "weight": _r3(n / count),
            }
        else:
            sectors[k] = {"meanHueDeg": 0.0, "meanSat": 0.0, "meanLuma": 0.5, "weight": 0.0}

    # Micro texture (Laplacian on luma)
    L2 = L.reshape(nh, nw)
    lap = np.zeros_like(L2)
    interior = L2[1:-1, 1:-1]
    lap[1:-1, 1:-1] = np.abs(
        4 * interior - L2[:-2, 1:-1] - L2[2:, 1:-1] - L2[1:-1, :-2] - L2[1:-1, 2:]
    )
    micro = float(lap.mean() / 1023)

    # Luma percentiles
    sl = np.sort(L.ravel())
    def pctl(frac): return sl[min(len(sl) - 1, int(count * frac))]
    p02, p25, p50, p75, p98 = pctl(0.02), pctl(0.25), pctl(0.50), pctl(0.75), pctl(0.98)

    # Zone parades
    def zone_parade(mask):
        n = int(mask.sum())
        if n == 0:
            return {"R": 0.0, "G": 0.0, "B": 0.0}
        return {"R": _r1(R[mask].mean()), "G": _r1(G[mask].mean()), "B": _r1(B[mask].mean())}
    sh = zone_parade(L2 <= p25)
    md = zone_parade((L2 > p25) & (L2 < p75))
    hi = zone_parade(L2 >= p75)

    # ROI pin sampling (optional)
    roi_out: Dict[str, Any] = {}
    if roi_pins:
        for pin_key in ("wb", "skin"):
            pin = roi_pins.get(pin_key)
            if not pin:
                continue
            px = int(min(w - 1, max(0, pin[0] * w)))
            py = int(min(h - 1, max(0, pin[1] * h)))
            r10 = rgb[py, px, 0] * 1023
            g10 = rgb[py, px, 1] * 1023
            b10 = rgb[py, px, 2] * 1023
            roi_out[pin_key] = {
                "x": round(float(pin[0]), 4), "y": round(float(pin[1]), 4),
                "R": _r1(r10), "G": _r1(g10), "B": _r1(b10),
                "L": _r1(0.2126 * r10 + 0.7152 * g10 + 0.0722 * b10),
            }

    return {
        "width": int(w), "height": int(h),
        "luma10Bit": {"p02": _r1(p02), "p25": _r1(p25), "p50": _r1(p50), "p75": _r1(p75), "p98": _r1(p98)},
        "paradeShadows": sh, "paradeMidtones": md, "paradeHighlights": hi,
        "sectors": sectors,
        "skinStats": {
            "detectedPct": _r1(skin_pct), "meanAngleDeg": _r1(skin_angle),
            "meanLuma10Bit": _r1(skin_lum), "meanSatPct": _r1(skin_sat * 100),
        },
        "microTextureScore": _r2(micro),
        "meanSatPct": _r1((sat.mean()) * 100),
        **({"roi": roi_out} if roi_out else {}),
    }


def solve_9node_recipe(src: Dict, ref: Dict) -> Dict[str, Any]:
    """Deterministic full 9-node recipe from telemetry. Mirrors solveComplete9NodeRecipe."""
    evDelta = _r2(np.log2(max(ref["luma10Bit"]["p50"], 1) / max(src["luma10Bit"]["p50"], 1)))
    rGain = _r3(_clamp(ref["paradeHighlights"]["R"] / max(src["paradeHighlights"]["R"], 1), 0.75, 1.3))
    gGain = _r3(_clamp(ref["paradeHighlights"]["G"] / max(src["paradeHighlights"]["G"], 1), 0.75, 1.3))
    bGain = _r3(_clamp(ref["paradeHighlights"]["B"] / max(src["paradeHighlights"]["B"], 1), 0.75, 1.3))

    liftY = _r3(_clamp((ref["luma10Bit"]["p02"] - src["luma10Bit"]["p02"]) / 1023 * 0.45, -0.06, 0.06))
    liftR = _r3(_clamp((ref["paradeShadows"]["R"] - src["paradeShadows"]["R"]) / 1023 * 0.18, -0.04, 0.04))
    liftG = _r3(_clamp((ref["paradeShadows"]["G"] - src["paradeShadows"]["G"]) / 1023 * 0.18, -0.04, 0.04))
    liftB = _r3(_clamp((ref["paradeShadows"]["B"] - src["paradeShadows"]["B"]) / 1023 * 0.18, -0.04, 0.04))

    gammaR = _r3(_clamp((ref["paradeMidtones"]["R"] - src["paradeMidtones"]["R"]) / 1023 * 0.15, -0.04, 0.04))
    gammaG = _r3(_clamp((ref["paradeMidtones"]["G"] - src["paradeMidtones"]["G"]) / 1023 * 0.15, -0.04, 0.04))
    gammaB = _r3(_clamp((ref["paradeMidtones"]["B"] - src["paradeMidtones"]["B"]) / 1023 * 0.15, -0.04, 0.04))

    srcSpread = max(src["luma10Bit"]["p98"] - src["luma10Bit"]["p02"], 1)
    refSpread = max(ref["luma10Bit"]["p98"] - ref["luma10Bit"]["p02"], 1)
    contrastMult = _r3(_clamp(refSpread / srcSpread, 0.8, 1.25))

    hueVsHue, hueVsSat, hueVsLum, colorSlice = {}, {}, {}, {}
    for k in ["red", "yellow", "green", "cyan", "blue", "magenta"]:
        dHue = ref["sectors"][k]["meanHueDeg"] - src["sectors"][k]["meanHueDeg"]
        if dHue > 180: dHue -= 360
        if dHue < -180: dHue += 360
        hueVsHue[k] = _r1(_clamp(dHue * 0.5, -18, 18))
        dSat = ref["sectors"][k]["meanSat"] - src["sectors"][k]["meanSat"]
        hueVsSat[k] = _r3(_clamp(dSat * 0.65, -0.25, 0.25))
        dLum = ref["sectors"][k]["meanLuma"] - src["sectors"][k]["meanLuma"]
        hueVsLum[k] = _r3(_clamp(dLum * 0.5, -0.2, 0.2))
        colorSlice[k] = _r3(_clamp(dSat * 0.4 - dLum * 0.35, -0.25, 0.25))
    colorSlice["skin"] = _r3(_clamp((ref["skinStats"]["meanSatPct"] - src["skinStats"]["meanSatPct"]) * 0.004, -0.1, 0.12))

    grainDelta = ref["microTextureScore"] - src["microTextureScore"]

    return {
        "metadata": {
            "resolve_version_target": "19.x / 20.x",
            "timeline_color_space": "DaVinci Wide Gamut / Intermediate",
            "output_color_space": "Rec.709 Gamma 2.4",
            "overall_confidence": "medium",
        },
        "delta_summary": {
            "exposure_ev_delta": evDelta,
            "white_point_shift": "Gain R:%s G:%s B:%s" % (rGain, gGain, bGain),
            "contrast_character": "Lifted filmic toe" if liftY > 0.005 else "Deep anchored toe",
            "split_tone_pair": "Shadow B:%s vs Highlight R:%s" % (
                liftB, rGain),
        },
        "nodes": [
            {
                "id": "01_CST_IN", "label": "INPUT_CST", "type": "Serial",
                "purpose": "Normalize assumed display encoding into DaVinci Wide Gamut / Intermediate",
                "controls": {
                    "input_color_space": "Rec.709", "input_gamma": "Gamma 2.4",
                    "output_color_space": "DaVinci Wide Gamut", "output_gamma": "DaVinci Intermediate",
                    "tone_mapping_method": "None", "gamut_mapping_method": "None",
                },
                "scope_verification": {"gamut_clipping_pct": 0.0},
                "confidence": "low",
            },
            {
                "id": "02_BAL", "label": "WB_PRINTER_LIGHTS", "type": "Serial",
                "purpose": "Align highlight white-point balance across RGB Parade",
                "controls": {
                    "temp_shift": _r1((rGain - bGain) * 1400),
                    "tint_shift": _r1((1.0 - gGain) * 280),
                    "offset_rgb": {"R": _r2(25 + gammaR * 18), "G": _r2(25 + gammaG * 18),
                                   "B": _r2(25 + gammaB * 18), "neutral": 25.0},
                    "gain_rgb": {"R": rGain, "G": gGain, "B": bGain, "neutral": 1.0},
                },
                "scope_verification": {"rgb_parade_white_10bit": ref["paradeHighlights"]},
                "confidence": "high",
            },
            {
                "id": "03_EXP", "label": "HDR_EXPOSURE", "type": "Serial",
                "purpose": "Bridge global, shadow, and highlight exposure delta in stops",
                "controls": {
                    "hdr_global_exposure_ev": evDelta,
                    "hdr_shadow_exposure_ev": _r2(_clamp(liftY * 3.5, -0.5, 0.5)),
                    "hdr_highlight_exposure_ev": _r2(_clamp((ref["luma10Bit"]["p98"] - src["luma10Bit"]["p98"]) / 1023 * 1.2, -0.6, 0.6)),
                },
                "scope_verification": {
                    "target_midtone_p50_10bit": ref["luma10Bit"]["p50"],
                    "target_highlight_p98_10bit": ref["luma10Bit"]["p98"],
                },
                "confidence": "high",
            },
            {
                "id": "04_CONTRAST", "label": "TONAL_ARCHITECTURE", "type": "Serial",
                "purpose": "Set toe floor, midtone pivot, and 5-point custom luma shoulder",
                "controls": {
                    "contrast": contrastMult,
                    "pivot": _r3(_clamp(ref["luma10Bit"]["p50"] / 1023, 0.32, 0.55)),
                    "lift_yrgb": {"Y": liftY, "R": 0.0, "G": 0.0, "B": 0.0, "neutral": 0.0},
                    "gamma_yrgb": {"Y": _r3(evDelta * 0.02), "R": 0.0, "G": 0.0, "B": 0.0, "neutral": 0.0},
                    "gain_yrgb": {"Y": _r3(_clamp(ref["luma10Bit"]["p98"] / max(src["luma10Bit"]["p98"], 1), 0.85, 1.15)),
                                  "R": 1.0, "G": 1.0, "B": 1.0, "neutral": 1.0},
                    "custom_curve_y_points": [
                        {"x": 0.0, "y": _r3(ref["luma10Bit"]["p02"] / 1023)},
                        {"x": 0.25, "y": _r3(ref["luma10Bit"]["p25"] / 1023)},
                        {"x": 0.5, "y": _r3(ref["luma10Bit"]["p50"] / 1023)},
                        {"x": 0.75, "y": _r3(ref["luma10Bit"]["p75"] / 1023)},
                        {"x": 1.0, "y": _r3(ref["luma10Bit"]["p98"] / 1023)},
                    ],
                },
                "scope_verification": {
                    "target_black_floor_p02_10bit": ref["luma10Bit"]["p02"],
                    "target_highlight_shoulder_p98_10bit": ref["luma10Bit"]["p98"],
                },
                "confidence": "high",
            },
            {
                "id": "05_SKIN", "label": "SKIN_VECTOR_LOCK", "type": "Parallel",
                "purpose": "Anchor skin vector near 123deg line and preserve natural facial luma variance",
                "controls": {
                    "qualifier_hsl": {
                        "hue_center_deg": 123.0, "hue_width_deg": 24.0,
                        "sat_min_pct": 12.0, "sat_max_pct": 66.0,
                        "luma_min_pct": 22.0, "luma_max_pct": 84.0,
                        "denoise_radius": 8.0, "blur_radius": 6.0,
                    },
                    "skin_hue_rotation_deg": _r1(_clamp(123.0 - src["skinStats"]["meanAngleDeg"], -8.0, 8.0)),
                    "skin_luma_offset": _r3(_clamp((ref["skinStats"]["meanLuma10Bit"] - src["skinStats"]["meanLuma10Bit"]) / 2048, -0.04, 0.04)),
                    "skin_subtractive_density": colorSlice["skin"],
                    "skin_sat": _r1(_clamp(50 + (ref["skinStats"]["meanSatPct"] - src["skinStats"]["meanSatPct"]) * 0.5, 42.0, 58.0)),
                },
                "scope_verification": {
                    "skin_vector_angle_deg": 123.0,
                    "skin_luma_10bit_range": [_r1(ref["skinStats"]["meanLuma10Bit"] - 55),
                                              _r1(ref["skinStats"]["meanLuma10Bit"] + 55)],
                },
                "confidence": "medium" if src["skinStats"]["detectedPct"] > 1 else "low",
            },
            {
                "id": "06_LOOK_DEV", "label": "COLOR_SEPARATION", "type": "Serial",
                "purpose": "Apply shadow/highlight split-toning, 6-vector Hue curves, and Color Slice density",
                "controls": {
                    "split_tone_shadows_lift_rgb": {"R": liftR, "G": liftG, "B": liftB, "neutral": 0.0},
                    "split_tone_midtones_gamma_rgb": {"R": gammaR, "G": gammaG, "B": gammaB, "neutral": 0.0},
                    "split_tone_highlights_gain_rgb": {
                        "R": _r3(1 + (rGain - 1) * 0.5), "G": _r3(1 + (gGain - 1) * 0.5),
                        "B": _r3(1 + (bGain - 1) * 0.5), "neutral": 1.0},
                    "hue_vs_hue_deg": hueVsHue,
                    "hue_vs_sat_delta": hueVsSat,
                    "hue_vs_lum_delta": hueVsLum,
                    "color_slice_density": colorSlice,
                    "luma_vs_sat_curve": {
                        "shadow_sat_mult": 0.82 if liftY > 0.005 else 0.92,
                        "midtone_sat_mult": 1.0,
                        "highlight_sat_mult": 0.78 if ref["luma10Bit"]["p98"] < 940 else 0.9,
                    },
                    "global_sat": _r1(_clamp(50 + (ref["meanSatPct"] - src["meanSatPct"]) * 0.65, 25.0, 75.0)),
                },
                "scope_verification": {
                    "shadow_vector_angle_deg": 208.0 if liftB > liftR else 38.0,
                    "highlight_vector_angle_deg": 38.0 if rGain >= bGain else 205.0,
                },
                "confidence": "medium",
            },
            {
                "id": "07_SEC_BG", "label": "ENV_OUTSIDE_GRADE", "type": "Outside",
                "purpose": "Grade background environment independently using inverted 05_SKIN matte",
                "controls": {
                    "source_key": "05_SKIN_INVERTED",
                    "bg_contrast": _r3(_clamp(1 + (contrastMult - 1) * 0.4, 0.9, 1.12)),
                    "bg_sat": _r1(_clamp(50 + (ref["meanSatPct"] - src["meanSatPct"]) * 0.45, 30.0, 68.0)),
                    "bg_gamma_rgb": {"R": _r3(gammaR * 0.6), "G": _r3(gammaG * 0.6), "B": _r3(gammaB * 0.6), "neutral": 0.0},
                    "bg_color_slice_density": _r3(_clamp((ref["meanSatPct"] - src["meanSatPct"]) * 0.005, -0.15, 0.2)),
                },
                "scope_verification": {
                    "subject_background_separation_delta_10bit": _r1(abs(ref["skinStats"]["meanLuma10Bit"] - ref["luma10Bit"]["p50"])),
                },
                "confidence": "low",
            },
            {
                "id": "08_TEXTURE", "label": "OPTICAL_FINISH", "type": "Serial",
                "purpose": "Apply optical halation, highlight bloom, micro-contrast, and film grain cohesion",
                "controls": {
                    "midtone_detail": _r1(_clamp(grainDelta * 400, -18.0, 18.0)),
                    "halation_strength": 0.12 if ref["luma10Bit"]["p98"] < 930 else 0.04,
                    "halation_threshold_ire": 84.0,
                    "halation_spread": 0.24,
                    "glow_bloom_threshold": 0.86,
                    "glow_bloom_spread": 0.18 if ref["luma10Bit"]["p98"] < 930 else 0.08,
                    "film_grain_preset": "35mm 500T" if grainDelta > 0.004 else "35mm 250D",
                    "film_grain_size": 0.26,
                    "film_grain_strength": _r2(_clamp(0.12 + max(0.0, grainDelta * 8), 0.08, 0.35)),
                },
                "scope_verification": {
                    "specular_rolloff_smoothness": "filmic_shoulder" if ref["luma10Bit"]["p98"] < 940 else "crisp_digital",
                },
                "confidence": "low",
            },
            {
                "id": "09_CST_OUT", "label": "OUTPUT_REC709", "type": "Serial",
                "purpose": "Transform DaVinci Wide Gamut / Intermediate to Rec.709 Gamma 2.4 display output",
                "controls": {
                    "input_color_space": "DaVinci Wide Gamut", "input_gamma": "DaVinci Intermediate",
                    "output_color_space": "Rec.709", "output_gamma": "Gamma 2.4",
                    "tone_mapping_method": "DaVinci", "luminance_mapping_max_nits": 100,
                    "gamut_mapping_method": "Saturation Compression", "saturation_compression_knee": 0.85,
                },
                "scope_verification": {"legal_range_10bit": [0, 1023]},
                "confidence": "high",
            },
        ],
        "connections": [
            {"from": "01_CST_IN", "to": "02_BAL", "channel": "RGB"},
            {"from": "02_BAL", "to": "03_EXP", "channel": "RGB"},
            {"from": "03_EXP", "to": "04_CONTRAST", "channel": "RGB"},
            {"from": "04_CONTRAST", "to": "05_SKIN", "channel": "RGB"},
            {"from": "04_CONTRAST", "to": "06_LOOK_DEV", "channel": "RGB"},
            {"from": "05_SKIN", "to": "07_SEC_BG", "channel": "Key"},
            {"from": "06_LOOK_DEV", "to": "08_TEXTURE", "channel": "RGB"},
            {"from": "07_SEC_BG", "to": "08_TEXTURE", "channel": "RGB"},
            {"from": "08_TEXTURE", "to": "09_CST_OUT", "channel": "RGB"},
        ],
    }
