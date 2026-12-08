"""Gap 1 — DaVinci Intermediate working-space sandwich.

Wraps the grading stack so it operates in DI log space (middle grey 0.336,
not 0.18 linear), matching Resolve's 01_CST_IN -> 09_CST_OUT domain. The
exact BMD DI OETF/EOTF in colorscience.transfer_functions are used to enter
and exit the DI domain around the (linear-light) grading operators.
"""
import numpy as np
import torch


def apply_grading_stack_di(rgb, params, device="cpu"):
    """Grade in the DaVinci Intermediate log working space.

    rgb: (H,W,3) linear Rec.709 [0,1] tensor.
    1. linear -> DI log (OETF)          [enter DI working space]
    2. apply the (DI-domain) grading stack
    3. DI log -> linear (EOTF)          [exit to linear for Rec.709 gamma]
    """
    from image2look.colorscience.transfer_functions import (
        linear_to_davinci_intermediate, davinci_intermediate_to_linear)
    from image2look.v2.grading_stack import apply_grading_stack

    arr = rgb.detach().to(device).float()
    # enter DI log
    di = torch.from_numpy(
        linear_to_davinci_intermediate(arr.cpu().numpy().astype(np.float64)).astype(np.float32)
    ).to(device)
    # grade in DI domain
    out_di = apply_grading_stack(di, params, device=device)
    # exit to linear
    out_lin = torch.from_numpy(
        davinci_intermediate_to_linear(out_di.cpu().numpy().astype(np.float64)).astype(np.float32)
    ).to(device)
    return torch.clamp(out_lin, 0.0, 1.0)


def di_mitigrey_check() -> dict:
    """Sanity: 0.18 linear must map to ~0.336 DI (the spec's middle-grey note)."""
    from image2look.colorscience.transfer_functions import linear_to_davinci_intermediate
    mg = float(linear_to_davinci_intermediate(np.array([0.18]))[0])
    return {"linear_018_to_di": round(mg, 4), "expected": 0.336, "ok": abs(mg - 0.336) < 0.01}
