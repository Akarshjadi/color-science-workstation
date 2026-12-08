"""Transfer function implementations with pinned conventions."""
import numpy as np

def encode_gamma24(linear: np.ndarray) -> np.ndarray:
    """Linear -> Gamma 2.4 encoded."""
    out = np.where(linear < 0.018, 4.5 * linear, 1.099 * np.power(np.clip(linear, 1e-7, None), 1/2.4) - 0.099)
    return np.clip(out, 0.0, 1.0)

def decode_gamma24(encoded: np.ndarray) -> np.ndarray:
    """Gamma 2.4 encoded -> linear."""
    out = np.where(encoded < 0.0814572, encoded / 4.5, np.power((encoded + 0.099) / 1.099, 2.4))
    return out

def encode_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear sRGB -> sRGB encoded."""
    out = np.where(linear < 0.0031308, 12.92 * linear, 1.055 * np.power(np.clip(linear, 1e-7, None), 1/2.4) - 0.055)
    return np.clip(out, 0.0, 1.0)

def decode_srgb(encoded: np.ndarray) -> np.ndarray:
    """sRGB encoded -> linear sRGB."""
    out = np.where(encoded < 0.04045, encoded / 12.92, np.power((encoded + 0.055) / 1.055, 2.4))
    return out


# =========================================================================
# DaVinci Intermediate (BMD) log working-space OETF / EOTF  (Gap 1)
# Exact Blackmagic constants. Middle grey = 0.5 log, 0.18 linear ~ 0.336 DI.
# =========================================================================
DI_A, DI_B, DI_C, DI_M, DI_LIN_CUT = 0.0075, 7.0, 0.07329248, 10.44426855, 0.00262409


def linear_to_davinci_intermediate(x: np.ndarray) -> np.ndarray:
    """Exact BMD DI OETF: linear light [0,1] -> DaVinci Intermediate log [0,1]."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(
        x <= DI_LIN_CUT,
        x * DI_M,
        (np.log2(x + DI_A) + DI_B) * DI_C,
    )


def davinci_intermediate_to_linear(di: np.ndarray) -> np.ndarray:
    """Exact inverse EOTF: DI log [0,1] -> linear light [0,1]."""
    di = np.asarray(di, dtype=np.float64)
    # OETF inverse: x = 2**((di/DI_C - DI_B)) - DI_A  above the cut
    di_lin = np.where(
        di <= DI_M * DI_LIN_CUT,
        di / DI_M,
        np.power(2.0, (di / DI_C - DI_B)) - DI_A,
    )
    return np.clip(di_lin, 0.0, 1.0)
