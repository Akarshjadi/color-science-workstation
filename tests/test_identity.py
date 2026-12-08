# tests/test_identity.py
import numpy as np
import pytest

def test_identity_lut():
    """Identity LUT should be a no-op."""
    from image2look.lut.cube_writer import write_cube, read_cube
    from image2look.lut.lattice import generate_lattice
    
    res = 33
    lattice = generate_lattice(res)
    # Identity: output = input
    write_cube("/tmp/identity.cube", lattice, res)
    vals, r = read_cube("/tmp/identity.cube")
    assert r == res
    assert np.allclose(vals, lattice, atol=1e-5)
    print("Identity LUT test passed")

def test_rec709_roundtrip():
    """Encode then decode should return original."""
    from image2look.colorscience.conversion import encode_rec709_gamma24, decode_rec709_gamma24
    
    linear = np.random.default_rng(42).random((100, 100, 3)) * 0.8
    encoded = encode_rec709_gamma24(linear)
    decoded = decode_rec709_gamma24(encoded)
    
    # Should be close (roundtrip error)
    assert np.allclose(linear, decoded, atol=0.02), "Rec.709 roundtrip failed"
    print("Rec.709 roundtrip test passed")

def test_oklab_roundtrip():
    """OKLab roundtrip should preserve RGB."""
    from image2look.colorscience.conversion import rgb_to_oklab, oklab_to_rgb
    
    linear = np.random.default_rng(42).random((50, 50, 3)) * 0.6
    oklab = rgb_to_oklab(linear)
    back = oklab_to_rgb(oklab)
    
    assert np.allclose(linear, back, atol=1e-4), "OKLab roundtrip failed"
    print("OKLab roundtrip test passed")
