"""Reusable forward pass for the Resolve-equivalent grading stack.

Mirrors pass_b's forward pass (balance -> contrast -> primary wheels ->
hue/sat -> HDR wheels -> color slice -> color warper -> final trim) so
previews, per-node audits, and re-renders apply the exact same operations.
All params are plain floats (sv_* are 6-lists); stack order is identical to
the optimizer so a solved recipe reproduces its result.
"""
import torch
from .balance import BalanceNode
from .contrast import ContrastNode
from .primary_wheels import PrimaryWheelsNode
from .hue_sat import HueSatNode
from .final_trim import FinalTrimNode
from .hdr_wheels import HDRWheelsNode
from .color_slice import ColorSliceNode
from .color_warper import ColorWarperNode

# Neutral default param dict (matches pass_b starting point). All-zero /
# identity values so a fresh stack is a no-op.
_NEUTRAL = {
    "exposure_stops": 0.0, "temp_shift": 0.0, "tint_shift": 0.0,
    "contrast": 1.0, "pivot": 0.435,
    "curve_b": 0.0, "curve_s25": 0.25, "curve_m50": 0.5, "curve_h75": 0.75, "curve_w": 1.0,
    "lift_r": 0.0, "lift_g": 0.0, "lift_b": 0.0,
    "gamma_r": 1.0, "gamma_g": 1.0, "gamma_b": 1.0,
    "gain_r": 1.0, "gain_g": 1.0, "gain_b": 1.0,
    "sv_hue": [0.0] * 6, "sv_sat": [1.0] * 6, "sv_lum": [0.0] * 6,
    "skin_hue": 0.0, "skin_sat": 0.0, "skin_prot": 0.0,
    "saturation_mult": 1.0,
    # HDR wheels (6 zones): 18 offsets (6x RGB) + 6 exp + range/falloff
    "hdr_zone_offsets": [0.0] * 18,
    "hdr_zone_exp": [0.0] * 6,
    "hdr_range": 0.5, "hdr_falloff": 0.5,
    # Color slice (6 sectors x [density,sat,hue] + skin wedge)
    "slice_density": [0.0] * 6, "slice_sat": [1.0] * 6, "slice_hue": [0.0] * 6,
    "slice_skin_density": 0.0, "slice_skin_sat": 1.0, "slice_skin_hue": 0.0,
    # Color warper (6 sectors x 2 sat-rows: dh, ds)
    "warper_dh": [0.0] * 12, "warper_ds": [1.0] * 12,
    # filmic texture
    "film_grain_strength": 0.0, "midtone_detail": 0,
}


def _t(v, device, shape=None):
    t = torch.tensor(v if not isinstance(v, (int, float)) else float(v), dtype=torch.float32, device=device)
    if shape == 6:
        t = t if t.dim() > 0 else torch.tensor(v, dtype=torch.float32, device=device)
    return t


def _tn(v, device, n):
    """tensor of length n (for 18-lists etc.); scalar broadcasts."""
    if isinstance(v, (int, float)):
        v = [float(v)] * n
    v = list(v)
    if len(v) < n:
        v = v + [v[-1] if v else 0.0] * (n - len(v))
    return torch.tensor(v[:n], dtype=torch.float32, device=device)


def apply_grading_stack(rgb: torch.Tensor, p: dict, device: str = "cpu") -> torch.Tensor:
    """Apply the full grading stack to a (H,W,3) [0,1] linear tensor.

    p: dict; missing keys fall back to neutral. Returns clamped [0,1] tensor.
    """
    merged = {k: p.get(k, _NEUTRAL[k]) for k in _NEUTRAL}
    src = rgb.detach().to(device).float()

    balance = BalanceNode()
    contrast_node = ContrastNode()
    wheels = PrimaryWheelsNode()
    huesat = HueSatNode()
    trim = FinalTrimNode()
    hdr = HDRWheelsNode()
    cslice = ColorSliceNode()
    cwarper = ColorWarperNode()

    skin_mask = torch.zeros_like(src[..., 0])
    sc = lambda k: _t(merged[k], device)
    sc6 = lambda k: _t(merged[k], device, shape=6)

    x = balance(src, sc("exposure_stops"), sc("temp_shift"), sc("tint_shift"))
    luma_curve = torch.stack([sc("curve_b"), sc("curve_s25"), sc("curve_m50"), sc("curve_h75"), sc("curve_w")])
    x = contrast_node(x, sc("contrast"), sc("pivot"), luma_curve)
    lift = torch.stack([sc("lift_r"), sc("lift_g"), sc("lift_b")])
    gamma = torch.stack([sc("gamma_r"), sc("gamma_g"), sc("gamma_b")])
    gain = torch.stack([sc("gain_r"), sc("gain_g"), sc("gain_b")])
    x = wheels(x, lift, gamma, gain)
    x = huesat(x, skin_mask, sc6("sv_hue"), sc6("sv_sat"), sc6("sv_lum"),
               sc("skin_hue"), sc("skin_sat"), sc("skin_prot"))

    # --- Operator parity (Gap 4): HDR wheels -> color slice -> color warper ---
    # HDR wheels: 6-zone smoothstep luma masks, applied after primary wheels
    zones = _tn(merged["hdr_zone_offsets"], device, 18).reshape(6, 3)
    zexp = _tn(merged["hdr_zone_exp"], device, 6)
    x = hdr(x, zones, zexp, merged["hdr_range"], merged["hdr_falloff"])

    # Color slice: 6-sector subtractive + skin wedge
    sector = torch.stack([
        _tn(merged["slice_density"], device, 6),
        _tn(merged["slice_sat"], device, 6),
        _tn(merged["slice_hue"], device, 6),
    ], dim=1)  # (6,3)
    skin = torch.tensor([merged["slice_skin_density"], merged["slice_skin_sat"], merged["slice_skin_hue"]],
                        dtype=torch.float32, device=device)
    x = cslice(x, sector, skin)

    # Color warper: bilinear hue-sat grid
    dh = _tn(merged["warper_dh"], device, 12).reshape(6, 2)
    ds = _tn(merged["warper_ds"], device, 12).reshape(6, 2)
    x = cwarper(x, dh, ds)

    # Final trim
    x = trim(x, sc("saturation_mult"), torch.tensor(0.0, device=device), torch.zeros(3, device=device))
    return torch.clamp(x, 0.0, 1.0)
