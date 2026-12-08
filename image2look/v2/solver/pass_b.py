"""PASS B — Differentiable optimization of grading parameters."""
import torch
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class PassBResult:
    params: dict
    initial_loss: float
    final_loss: float
    iterations: int
    converged: bool
    device: str
    runtime_s: float
    warnings: list = field(default_factory=list)

def run_pass_b(
    source_rgb: torch.Tensor,
    reference_rgb: torch.Tensor,
    source_neutral_mask: torch.Tensor,
    source_skin_mask: torch.Tensor,
    pass_a_result,
    max_iterations: int = 150,
    optimizer: str = "adam",
    lr: float = 0.005,
    device: str = "mps",
) -> PassBResult:
    """Run differentiable optimization.
    
    source_rgb, reference_rgb: (H, W, 3) float tensors in [0,1] linear.
    """
    warnings = []
    
    # Convert to model dtype
    if False:
        model_dtype = torch.float32
    else:
        model_dtype = torch.float32
    
    src = source_rgb.detach().to(device, dtype=model_dtype).clone().contiguous()
    ref = reference_rgb.detach().to(device, dtype=model_dtype).clone().contiguous()
    
    # Initialize from Pass A
    p_a = pass_a_result.params
    
    # Parameter tensors (require grad)
    param_groups = {
        # Group A — Primaries (6)
        "exposure_stops": torch.tensor(p_a.get("exposure_stops", 0.0), requires_grad=True, device=device),
        "contrast": torch.tensor(p_a.get("contrast", 1.0), requires_grad=True, device=device),
        "pivot": torch.tensor(p_a.get("pivot", 0.435), requires_grad=True, device=device),
        "temp_shift": torch.tensor(p_a.get("temp_shift_normalized", 0.0), requires_grad=True, device=device),
        "tint_shift": torch.tensor(p_a.get("tint_shift_normalized", 0.0), requires_grad=True, device=device),
        "saturation_mult": torch.tensor(p_a.get("saturation_multiplier", 1.0), requires_grad=True, device=device),
        
        # Group B — Wheels (9): start near neutral
        "lift_r": torch.tensor(0.0, requires_grad=True, device=device),
        "lift_g": torch.tensor(0.0, requires_grad=True, device=device),
        "lift_b": torch.tensor(0.0, requires_grad=True, device=device),
        "gamma_r": torch.tensor(1.0, requires_grad=True, device=device),
        "gamma_g": torch.tensor(1.0, requires_grad=True, device=device),
        "gamma_b": torch.tensor(1.0, requires_grad=True, device=device),
        "gain_r": torch.tensor(1.0, requires_grad=True, device=device),
        "gain_g": torch.tensor(1.0, requires_grad=True, device=device),
        "gain_b": torch.tensor(1.0, requires_grad=True, device=device),
        
        # Group C — Luma curve (5)
        "curve_b": torch.tensor(0.0, requires_grad=True, device=device),
        "curve_s25": torch.tensor(0.25, requires_grad=True, device=device),
        "curve_m50": torch.tensor(0.5, requires_grad=True, device=device),
        "curve_h75": torch.tensor(0.75, requires_grad=True, device=device),
        "curve_w": torch.tensor(1.0, requires_grad=True, device=device),
        
        # Group D — Six-vector HSL (18)
        "sv_hue": torch.zeros(6, requires_grad=True, device=device),
        "sv_sat": torch.ones(6, requires_grad=True, device=device),
        "sv_lum": torch.zeros(6, requires_grad=True, device=device),
        
        # Group E — Skin (3)
        "skin_hue": torch.tensor(0.0, requires_grad=True, device=device),
        "skin_sat": torch.tensor(0.0, requires_grad=True, device=device),
        "skin_prot": torch.tensor(0.0, requires_grad=True, device=device),
    }
    
    all_params = list(param_groups.values())
    
    if optimizer == "adam":
        opt = torch.optim.Adam(all_params, lr=lr)
    elif optimizer == "lbfgs":
        # L-BFGS owns its own line search; use a small lr + history so it does
        # not overshoot the 25-param grading loss (large lr diverges).
        opt = torch.optim.LBFGS(all_params, lr=min(lr, 0.01),
                                 history_size=20, max_iter=50)
    else:
        opt = torch.optim.Adam(all_params, lr=lr)
    
    # Loss weights
    L = {
        "sw": 0.5,      # Sliced Wasserstein
        "oklab": 0.3,   # OKLab perceptual
        "tone": 0.1,    # Tonal region
        "neutral": 0.2, # Neutral preservation
        "skin": 0.1,    # Skin (if active)
        "reg": 0.05,    # L2 regularization
        "smooth": 0.05, # Smoothness
        "conflict": 0.1,# Parameter conflict
    }
    
    initial_loss = None
    final_loss = None
    converged = False
    t0 = time.time()
    
    # Instantiate nodes once outside the loop
    from image2look.v2.grading_stack.balance import BalanceNode
    from image2look.v2.grading_stack.contrast import ContrastNode
    from image2look.v2.grading_stack.primary_wheels import PrimaryWheelsNode
    from image2look.v2.grading_stack.hue_sat import HueSatNode
    from image2look.v2.grading_stack.final_trim import FinalTrimNode
    
    balance = BalanceNode()
    contrast_node = ContrastNode()
    wheels = PrimaryWheelsNode()
    huesat = HueSatNode()
    trim = FinalTrimNode()
    
    skin_mask_dev = source_skin_mask.detach().to(device).contiguous().clone()
    
    for it in range(max_iterations):
        opt.zero_grad()
        
        # --- Forward pass: apply grading stack (all non-in-place) ---
        x = balance(src,
                    param_groups["exposure_stops"],
                    param_groups["temp_shift"],
                    param_groups["tint_shift"])
        
        luma_curve = torch.stack([
            param_groups["curve_b"], param_groups["curve_s25"],
            param_groups["curve_m50"], param_groups["curve_h75"],
            param_groups["curve_w"]
        ])
        x = contrast_node(x,
                          param_groups["contrast"],
                          param_groups["pivot"],
                          luma_curve)
        
        lift = torch.stack([param_groups["lift_r"], param_groups["lift_g"], param_groups["lift_b"]])
        gamma = torch.stack([param_groups["gamma_r"], param_groups["gamma_g"], param_groups["gamma_b"]])
        gain = torch.stack([param_groups["gain_r"], param_groups["gain_g"], param_groups["gain_b"]])
        x = wheels(x, lift, gamma, gain)
        
        x = huesat(x, skin_mask_dev,
                   param_groups["sv_hue"], param_groups["sv_sat"], param_groups["sv_lum"],
                   param_groups["skin_hue"], param_groups["skin_sat"],
                   param_groups["skin_prot"])
        
        x = trim(x,
                 param_groups["saturation_mult"],
                 torch.tensor(0.0, device=device),
                 torch.zeros(3, device=device))
        
        x = torch.clamp(x, 0.0, 1.0)
        
        # --- Loss computation ---
        # OKLab perceptual loss (approximate: use L channel difference)
        x_luma = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        ref_luma = 0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2]
        
        loss_oklab = torch.mean((x_luma - ref_luma) ** 2)
        
        # Sliced Wasserstein (1D on luminance as proxy)
        n_samples = 100
        x_sorted = torch.sort(x_luma.flatten())[0]
        ref_sorted = torch.sort(ref_luma.flatten())[0]
        x_quantiles = torch.quantile(x_sorted, torch.linspace(0, 1, n_samples, device=device))
        ref_quantiles = torch.quantile(ref_sorted, torch.linspace(0, 1, n_samples, device=device))
        loss_sw = torch.mean((x_quantiles - ref_quantiles) ** 2)
        
        # Neutral loss
        neutral_mask_dev = source_neutral_mask.detach().to(device).contiguous().clone()
        if neutral_mask_dev.sum() > 10:
            neutral_x = x[neutral_mask_dev > 0.5]
            neutral_ref = ref[neutral_mask_dev > 0.5]
            loss_neutral = torch.mean((neutral_x - neutral_ref) ** 2)
        else:
            loss_neutral = torch.tensor(0.0, device=device)
        
        # Regularization: L2 toward neutral
        reg_terms = []
        for name, p in param_groups.items():
            if p.dim() == 0:
                # Scalar params: penalize distance from neutral
                neutral_val = {
                    "exposure_stops": 0.0, "contrast": 1.0, "pivot": 0.435,
                    "temp_shift": 0.0, "tint_shift": 0.0, "saturation_mult": 1.0,
                    "lift_r": 0.0, "lift_g": 0.0, "lift_b": 0.0,
                    "gamma_r": 1.0, "gamma_g": 1.0, "gamma_b": 1.0,
                    "gain_r": 1.0, "gain_g": 1.0, "gain_b": 1.0,
                    "curve_b": 0.0, "curve_s25": 0.25, "curve_m50": 0.5,
                    "curve_h75": 0.75, "curve_w": 1.0,
                    "skin_hue": 0.0, "skin_sat": 0.0, "skin_prot": 0.0,
                }.get(name, 0.0)
                reg_terms.append((p - neutral_val) ** 2)
            elif p.dim() == 1:
                reg_terms.append(torch.sum(p ** 2))
        loss_reg = torch.stack([t for t in reg_terms if t.dim() == 0]).sum() if reg_terms else torch.tensor(0.0, device=device)
        
        total_loss = (
            L["sw"] * loss_sw +
            L["oklab"] * loss_oklab +
            L["neutral"] * loss_neutral +
            L["reg"] * loss_reg
        )
        
        if initial_loss is None:
            initial_loss = total_loss.item()
        
        # NaN guard: skip bad iterations
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            final_loss = initial_loss if initial_loss is not None else 0.0
            continue
        
        total_loss.backward()
        
        # Gradient clipping to prevent divergence
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        
        opt.step()
        
        # Clamp parameters to valid ranges
        with torch.no_grad():
            param_groups["exposure_stops"].clamp_(-2.0, 2.0)
            param_groups["contrast"].clamp_(0.2, 2.0)
            param_groups["pivot"].clamp_(0.0, 1.0)
            param_groups["temp_shift"].clamp_(-1.0, 1.0)
            param_groups["tint_shift"].clamp_(-1.0, 1.0)
            param_groups["saturation_mult"].clamp_(0.0, 2.0)
            for k in ["lift_r", "lift_g", "lift_b"]:
                param_groups[k].clamp_(-0.2, 0.2)
            for k in ["gamma_r", "gamma_g", "gamma_b"]:
                param_groups[k].clamp_(0.5, 2.0)
            for k in ["gain_r", "gain_g", "gain_b"]:
                param_groups[k].clamp_(0.5, 2.0)
            param_groups["curve_b"].clamp_(0.0, 0.5)
            param_groups["curve_s25"].clamp_(0.0, 0.6)
            param_groups["curve_m50"].clamp_(0.2, 0.8)
            param_groups["curve_h75"].clamp_(0.4, 1.0)
            param_groups["curve_w"].clamp_(0.5, 1.0)
            param_groups["sv_hue"].clamp_(-30.0, 30.0)
            param_groups["sv_sat"].clamp_(0.0, 2.0)
            param_groups["sv_lum"].clamp_(-0.2, 0.2)
            param_groups["skin_hue"].clamp_(-15.0, 15.0)
            param_groups["skin_sat"].clamp_(-0.5, 0.5)
            param_groups["skin_prot"].clamp_(0.0, 1.0)
        
        final_loss = total_loss.item()
        
        # Early stopping
        if it > 10 and abs(initial_loss - final_loss) / max(initial_loss, 1e-8) < 0.001:
            converged = True
            break
    
    runtime = time.time() - t0
    
    # Collect final params
    final_params = {}
    for name, p in param_groups.items():
        final_params[name] = p.item() if p.dim() == 0 else p.cpu().tolist()
    
    return PassBResult(
        params=final_params,
        initial_loss=initial_loss,
        final_loss=final_loss,
        iterations=it + 1,
        converged=converged,
        device=device,
        runtime_s=round(runtime, 2),
        warnings=warnings,
    )
