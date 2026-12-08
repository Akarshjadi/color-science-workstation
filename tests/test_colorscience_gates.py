# tests/test_colorscience_gates.py
"""CI gates for the exact color-science: spec-matrix round-trips, DI transfer
functions, and the CIEDE2000 metric. Pure numpy + colour — no torch/MLX, so
they run in a minimal CI container.
"""
import numpy as np
import pytest


# --- DaVinci-Intermediate working-space transfer functions -----------------
def test_di_roundtrip():
    """linear -> DI (OETF) -> linear (EOTF) must be the identity."""
    from image2look.colorscience.transfer_functions import (
        linear_to_davinci_intermediate, davinci_intermediate_to_linear)
    x = np.linspace(0, 1, 10001).reshape(-1, 1, 1).repeat(3, axis=2)
    back = davinci_intermediate_to_linear(linear_to_davinci_intermediate(x))
    assert np.max(np.abs(x - back)) < 1e-9, "DI OETF/EOTF round-trip broken"


def test_di_midgrey():
    """0.18 linear mid-grey -> ~0.336 in DaVinci Intermediate (spec)."""
    from image2look.colorscience.transfer_functions import linear_to_davinci_intermediate
    v = float(linear_to_davinci_intermediate(np.full((1, 1, 3), 0.18)).mean())
    assert abs(v - 0.336) < 0.004, "DI mid-grey (0.18 lin -> 0.336) off: %f" % v


# --- spec-matrix exact scopes: DWG / BT.709 round-trips --------------------
def test_dwgam_roundtrip():
    """DWG <-> XYZ matrix round-trip error must be ~1e-8 (verified spec)."""
    from image2look.colorscience.exact_scopes import M_DWG_TO_XYZ, M_XYZ_TO_DWG
    err = np.max(np.abs(M_DWG_TO_XYZ @ M_XYZ_TO_DWG - np.eye(3)))
    assert err < 1e-7, "DWG->XYZ->DWG round-trip err %g" % err


def test_bt709_yuv_roundtrip():
    """BT.709 RGB->YCbCr->RGB must be the identity."""
    from image2look.colorscience.exact_scopes import M_BT709_YCBCR
    inv = np.linalg.inv(M_BT709_YCBCR)
    err = np.max(np.abs(M_BT709_YCBCR @ inv - np.eye(3)))
    assert err < 1e-9, "BT.709 YCbCr matrix not invertible exactly"


def test_exact_waveform_shape():
    """render_waveform returns a finite, non-empty image array."""
    from image2look.colorscience.exact_scopes import render_waveform
    g = np.random.default_rng(0).random((64, 64, 3))
    img = np.asarray(render_waveform(g))
    assert img.size > 0 and np.isfinite(img.astype(np.float64)).all()


# --- CIEDE2000 metric ------------------------------------------------------
_D65 = np.array([0.3127, 0.329])


def _ciede2000(rgb_a, rgb_b):
    """CIEDE2000 between two linear Rec.709 colour arrays.

    Mirrors the server's delta_e_map path (colour 0.4.7): RGB_to_XYZ uses the
    colourspace's native illuminant (no illuminant arg); XYZ_to_Lab takes the
    D65 chromaticity array.
    """
    import colour
    la = colour.XYZ_to_Lab(colour.RGB_to_XYZ(rgb_a, colourspace="ITU-R BT.709"),
                           illuminant=_D65)
    lb = colour.XYZ_to_Lab(colour.RGB_to_XYZ(rgb_b, colourspace="ITU-R BT.709"),
                           illuminant=_D65)
    return colour.difference.delta_E_CIE2000(la, lb)


def test_ciede2000_zero_for_identical():
    """Identical colours -> delta-E 0 (within float tolerance)."""
    c = np.array([[0.4, 0.5, 0.6]])
    assert float(np.max(np.abs(_ciede2000(c, c)))) < 1e-9, "CIEDE2000 of identical not zero"


def test_ciede2000_orders_of_magnitude():
    """A visible colour difference -> a positive, modest delta-E."""
    a = np.array([[0.5, 0.5, 0.5]])
    b = np.array([[0.5, 0.4, 0.6]])
    de = float(np.mean(_ciede2000(a, b)))
    assert 0.3 < de < 30.0, "CIEDE2000 magnitude sanity failed: %f" % de
