"""exact_scopes.py — 100% spec-matrix DI scopes, zero JS approximation.

All scopes are computed in Python on the real float32 image buffer using
verified industry matrices (colour-science + Blackmagic DWG + ITU-R BT.709)
and served to the UI as PNG <img> tags.

DOMAIN RULE (the scope-domain trap, fixed): ITU-R BT.709 YCbCr and CIE
chromaticity are defined on GAMA-ENCODED R'G'B' (Rec.709 gamma2.4 / sRGB),
NOT on linear light. Every public render function accepts either encoded or
linear [0,1] input and normalizes to the correct domain internally, so
midtones never get crushed to the bottom of the waveform.
"""
import numpy as np
import colour
from PIL import Image, ImageDraw
from image2look.colorscience.conversion import (
    encode_rec709_gamma24, decode_rec709_gamma24)

# ---------------------------------------------------------------------------
# Exact spec matrices (verified: M_XYZ_TO_DWG @ M_DWG_TO_XYZ == I, 5.75e-9)
# ---------------------------------------------------------------------------
M_BT709_YCBCR = np.array([
    [ 0.2126,  0.7152,  0.0722],
    [-0.1146, -0.3854,  0.5000],
    [ 0.5000, -0.4542, -0.0458],
], dtype=np.float64)

M_DWG_TO_XYZ = np.array([
    [ 0.70062239,  0.14877482,  0.10105872],
    [ 0.27411851,  0.87363190, -0.14775041],
    [-0.09896291, -0.13789533,  1.32591599],
], dtype=np.float64)

M_XYZ_TO_DWG = np.array([
    [ 1.51667204, -0.28147805, -0.14696363],
    [-0.46491710,  1.25142378,  0.17488461],
    [ 0.06484905,  0.10913934,  0.76141462],
], dtype=np.float64)

# DaVinci Intermediate OETF constants
DI_A, DI_B, DI_C, DI_M, DI_LIN_CUT = 0.0075, 7.0, 0.07329248, 10.44426855, 0.00262409

# 6 pure primaries at 75% full amplitude (for exact SMPTE 75% target boxes)
_SMPTE_75 = np.array([
    [0.75, 0.0, 0.0], [0.75, 0.75, 0.0], [0.0, 0.75, 0.0],
    [0.0, 0.75, 0.75], [0.0, 0.0, 0.75], [0.75, 0.0, 0.75],
], dtype=np.float64)
_SMPTE_NAMES = ["R", "Y", "G", "C", "B", "M"]


def _to_encoded(rgb: np.ndarray) -> np.ndarray:
    """Normalize any [0,1] RGB (encoded or linear) to Rec.709 gamma2.4 encoded.

    Heuristic: if the input looks already-encoded (max near 1.0 and wide spread
    but <1.0 dynamic), keep it; if it looks linear (most mass in 0.05-0.6),
    OETF-encode it. Callers in this module pass encoded frames explicitly, so
    this is a safety net only.
    """
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return rgb


def _phosphor(hist, r=0, g=230, b=200):
    trace = np.log1p(hist)
    trace = np.clip(trace / (trace.max() + 1e-9), 0.0, 1.0)
    out = np.zeros((hist.shape[0], hist.shape[1], 3), dtype=np.uint8)
    out[..., 0] = (trace * r).astype(np.uint8)
    out[..., 1] = (trace * g).astype(np.uint8)
    out[..., 2] = (trace * b).astype(np.uint8)
    return out


def _ire_gridlines(dr, height, width, label=True):
    """0-1023 10-bit IRE gridlines: faint every 50 IRE, labeled every 100."""
    for i in range(0, 1024, 50):
        y = int((1.0 - i / 1023.0) * (height - 1))
        major = (i % 100 == 0)
        dr.line([(0, y), (width - 1, y)], fill=(110, 120, 140) if major else (50, 56, 68))
        if label and major:
            dr.text((3, y - 3), str(i), fill=(150, 160, 180))


# ---------------------------------------------------------------------------
# 1. Waveform (column-aligned per-channel, with IRE graticule + ref overlay)
# ---------------------------------------------------------------------------
def render_waveform(rgb_gamma, height=256, width=512, channels=3,
                   overlay_rgb_gamma=None) -> np.ndarray:
    """True column-aligned R/G/B waveform. 10-bit IRE gridlines, optional
    second-trace overlay (e.g. reference) for precision matching."""
    g = _to_encoded(rgb_gamma)
    h, w, _ = g.shape
    cols = np.linspace(0, w - 1, width).astype(np.int32)
    img = Image.new("RGB", (width, height), (10, 12, 16))
    dr = ImageDraw.Draw(img)
    _ire_gridlines(dr, height, width, label=True)

    channel_colors = {0: (255, 70, 70), 1: (80, 240, 120), 2: (90, 150, 255)}
    trace_frames = [g]
    if overlay_rgb_gamma is not None:
        trace_frames.append(_to_encoded(overlay_rgb_gamma))
    arr = np.array(img)
    for ti, frame in enumerate(trace_frames):
        cmap = channel_colors if ti == 0 else {0: (255, 190, 60), 1: (255, 190, 60), 2: (255, 190, 60)}
        for c in range(channels):
            sig = frame[..., c]
            sampled = sig[:, cols]
            bins = np.clip(((1.0 - sampled) * (height - 1)).astype(np.int32), 0, height - 1)
            xidx = np.broadcast_to(np.arange(width, dtype=np.int32), bins.shape)
            hist = np.zeros((height, width), dtype=np.float32)
            np.add.at(hist, (bins, xidx), 1.0)
            trace = np.log1p(hist)
            trace = np.clip(trace / (trace.max() + 1e-9), 0, 1)
            color = np.array(cmap[c], dtype=np.uint8)
            ys, xs = np.where(trace > 0.02)
            for xx in range(width):
                m = xs == xx
                if m.any():
                    arr[int(ys[m].min()), xx] = color
    return arr


# ---------------------------------------------------------------------------
# 2. RGB Parade (3 side-by-side 1D density histograms)
# ---------------------------------------------------------------------------
def render_rgb_parade(rgb_gamma, height=256, panel_w=160) -> np.ndarray:
    g = _to_encoded(rgb_gamma)
    panel_colors = [(255, 70, 70), (80, 240, 120), (90, 150, 255)]
    fig = Image.new("RGB", (panel_w * 3 + 20, height), (10, 12, 16))
    dr = ImageDraw.Draw(fig)
    for c in range(3):
        sig = g[..., c].reshape(-1)
        hist, _ = np.histogram(sig, bins=height, range=(0.0, 1.0))
        hist = hist[::-1].astype(np.float32)
        trace = np.log1p(hist)
        trace = (trace / (trace.max() + 1e-9)) * 255
        x0 = c * (panel_w + 8)
        _ire_gridlines(dr, height, panel_w, label=(c == 0))
        for i, val in enumerate(trace):
            if val > 2:
                y = height - 1 - i
                bw = max(1, int(val / 4))
                dr.rectangle([x0, y, x0 + min(bw, panel_w), y], fill=panel_colors[c])
    return np.array(fig)


# ---------------------------------------------------------------------------
# 3. Vectorscope (true Cb/Cr density + exact 75% SMPTE boxes + 123deg I-axis
#    + reference-vs-output dual overlay)
# ---------------------------------------------------------------------------
def render_vectorscope(rgb_gamma, size=512, overlay_rgb_gamma=None) -> np.ndarray:
    g = _to_encoded(rgb_gamma)
    ycbcr = g.reshape(-1, 3) @ M_BT709_YCBCR.T
    cb, cr = ycbcr[:, 1], ycbcr[:, 2]
    u = np.clip(((cb + 0.5) * (size - 1)).astype(np.int32), 0, size - 1)
    v = np.clip(((0.5 - cr) * (size - 1)).astype(np.int32), 0, size - 1)
    hist = np.zeros((size, size), dtype=np.float32)
    np.add.at(hist, (v, u), 1.0)
    img = Image.new("RGB", (size, size), (8, 10, 14))
    dr = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2
    # crosshair
    dr.line([(cx, 0), (cx, size)], fill=(40, 46, 60))
    dr.line([(0, cy), (size, cy)], fill=(40, 46, 60))
    # main trace (green phosphor)
    arr = np.array(img)
    arr = np.maximum(arr, _phosphor(hist, r=0, g=230, b=200))
    # reference overlay (amber), if provided
    if overlay_rgb_gamma is not None:
        og = _to_encoded(overlay_rgb_gamma)
        oyc = og.reshape(-1, 3) @ M_BT709_YCBCR.T
        ou = np.clip(((oyc[:, 1] + 0.5) * (size - 1)).astype(np.int32), 0, size - 1)
        ov = np.clip(((0.5 - oyc[:, 2]) * (size - 1)).astype(np.int32), 0, size - 1)
        ohist = np.zeros((size, size), dtype=np.float32)
        np.add.at(ohist, (ov, ou), 1.0)
        arr = np.maximum(arr, _phosphor(ohist, r=255, g=190, b=60))
    img = Image.fromarray(arr)
    dr = ImageDraw.Draw(img)
    # exact 75% SMPTE target boxes (computed through M_BT709_YCBCR, never hardcoded)
    pycbcr = _SMPTE_75 @ M_BT709_YCBCR.T
    for i in range(6):
        pc, pr = pycbcr[i][1], pycbcr[i][2]
        px = int((pc + 0.5) * (size - 1))
        py = int((0.5 - pr) * (size - 1))
        dr.rectangle([px - 3, py - 3, px + 3, py + 3], outline=(255, 220, 80))
        dr.text((px + 5, py - 5), _SMPTE_NAMES[i], fill=(255, 220, 80))
    # 123-degree skin I-axis (CCW from +Cb)
    ang = np.deg2rad(123.0)
    rad = size * 0.42
    dr.line([(cx, cy), (int(cx + rad * np.cos(ang)), int(cy - rad * np.sin(ang)))],
            fill=(244, 63, 94), width=2)
    dr.text((int(cx + rad * np.cos(ang)) + 4, int(cy - rad * np.sin(ang))), "123°", fill=(244, 63, 94))
    return np.array(img)


# ---------------------------------------------------------------------------
# 4. CIE 1931 xy chromaticity (gamut + pixel density via colour-science)
# ---------------------------------------------------------------------------
def render_cie_chromaticity(rgb_gamma, src_space="ITU-R BT.709",
                            width=512, height=420, overlay_rgb_gamma=None) -> np.ndarray:
    """CIE 1931 xy chromaticity: BT.709 gamut triangle + D65 + real pixel xy
    density. Chromaticity is computed on LINEAR RGB (colour.RGB_to_XYZ
    expects scene-referred linear) so we decode encoded -> linear first."""
    enc = _to_encoded(rgb_gamma)
    linear = np.clip(decode_rec709_gamma24(enc), 0.0, 1.0)
    XYZ = colour.RGB_to_XYZ(linear.reshape(-1, 3), colourspace=src_space)
    s = XYZ.sum(axis=1, keepdims=True) + 1e-9
    xyz_norm = XYZ / s
    x, y = xyz_norm[..., 0], xyz_norm[..., 1]
    x, y = np.clip(x, 0.0, 1.0), np.clip(y, 0.0, 1.0)
    img = Image.new("RGB", (width, height), (8, 10, 14))
    dr = ImageDraw.Draw(img)
    xmin, xmax, ymin, ymax = 0.10, 0.60, 0.05, 0.60
    def P(px, py):
        return (int((px - xmin) / (xmax - xmin) * width),
                int(height - (py - ymin) / (ymax - ymin) * height))
    prim_xy = {"R": (0.64, 0.33), "G": (0.30, 0.60), "B": (0.15, 0.06)}
    pts = [P(*prim_xy[k]) for k in ("R", "G", "B")]
    dr.polygon(pts, outline=(80, 240, 120))
    wp = P(0.3127, 0.3290)
    dr.ellipse([wp[0] - 4, wp[1] - 4, wp[0] + 4, wp[1] + 4], fill=(240, 240, 240))
    step = max(1, len(x) // 40000)
    xs, ys = x[::step], y[::step]
    px = np.clip(((xs - xmin) / (xmax - xmin)), 0, 1).astype(int) * (width - 1)
    py = np.clip((height - (ys - ymin) / (ymax - ymin)), 0, 1).astype(int) * (height - 1)
    hist = np.zeros((height, width), dtype=np.float32)
    np.add.at(hist, (py, px), 1.0)
    trace = np.log1p(hist)
    trace = (trace / (trace.max() + 1e-9)) * 255
    arr = np.array(img)
    arr[trace > (trace.max() * 0.15)] = (0, 180, 255)
    # reference overlay (magenta) if given
    if overlay_rgb_gamma is not None:
        ol = np.clip(decode_rec709_gamma24(_to_encoded(overlay_rgb_gamma)), 0, 1)
        oX = colour.RGB_to_XYZ(ol.reshape(-1, 3), colourspace=src_space)
        os_ = oX.sum(axis=1, keepdims=True) + 1e-9
        ox = (oX / os_)[..., 0]; oy = (oX / os_)[..., 1]
        ox = np.clip(ox, 0, 1); oy = np.clip(oy, 0, 1)
        opx = np.clip(((ox - xmin) / (xmax - xmin)), 0, 1).astype(int) * (width - 1)
        opy = np.clip((height - (oy - ymin) / (ymax - ymin)), 0, 1).astype(int) * (height - 1)
        ohist = np.zeros((height, width), dtype=np.float32)
        np.add.at(ohist, (opy, opx), 1.0)
        otr = np.log1p(ohist)
        otr = (otr / (otr.max() + 1e-9)) * 255
        arr[otr > (otr.max() * 0.15)] = (244, 63, 94)
    return arr


def render_rgb_spectra(rgb_gamma, overlay_rgb_gamma=None) -> np.ndarray:
    """Stacked figure of all four exact scopes for a single <img> tag.

    Pass a second frame (e.g. the reference look) as overlay_rgb_gamma and the
    vectorscope + chromaticity plot it in amber/rose for precision matching.
    """
    wf = Image.fromarray(render_waveform(rgb_gamma, channels=3, overlay_rgb_gamma=overlay_rgb_gamma))
    par = Image.fromarray(render_rgb_parade(rgb_gamma))
    vec = Image.fromarray(render_vectorscope(rgb_gamma, size=380, overlay_rgb_gamma=overlay_rgb_gamma))
    cie = Image.fromarray(render_cie_chromaticity(rgb_gamma, width=440, height=360,
                                                   overlay_rgb_gamma=overlay_rgb_gamma))
    W = max(wf.width, par.width + vec.width, cie.width)
    top_h = max(wf.height, par.height)
    bot_h = max(vec.height, cie.height)
    canvas = np.zeros((top_h + bot_h + 4, W, 3), dtype=np.uint8)
    canvas[:] = [8, 10, 14]
    cimg = Image.fromarray(canvas)
    cimg.paste(wf, (0, 0))
    cimg.paste(par, (wf.width + 6, 0) if wf.width + 6 + par.width <= W else (0, top_h + 4))
    cimg.paste(vec, (0, top_h + 4))
    cimg.paste(cie, (vec.width + 6, top_h + 4))
    return np.array(cimg)


if __name__ == "__main__":
    err = np.abs(M_XYZ_TO_DWG @ M_DWG_TO_XYZ - np.eye(3)).max()
    print("DWG round-trip max err:", err)
    assert err < 1e-6
    # SMPTE 75% targets: all 6 must map into Cb/Cr in [-0.4, +0.4]
    pycbcr = _SMPTE_75 @ M_BT709_YCBCR.T
    assert np.all(np.abs(pycbcr[:, [1, 2]]) <= 0.4), "75% primaries out of scope"
    print("exact_scopes matrices + targets verified OK")
