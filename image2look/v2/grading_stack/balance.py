import torch
import torch.nn as nn

class BalanceNode(nn.Module):
    """Differentiable balance node (purely functional)."""
    
    def forward(self, rgb, exposure_stops, temp_shift, tint_shift):
        out = rgb * (2.0 ** exposure_stops)
        r_scale = 1.0 + 0.3 * temp_shift
        g_scale = 1.0 - 0.2 * tint_shift
        b_scale = 1.0 - 0.3 * temp_shift
        return torch.stack([
            out[..., 0] * r_scale,
            out[..., 1] * g_scale,
            out[..., 2] * b_scale,
        ], dim=-1)
