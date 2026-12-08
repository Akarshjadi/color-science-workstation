import torch
import torch.nn as nn

class PrimaryWheelsNode(nn.Module):
    """Differentiable split-tone wheels (purely functional)."""
    
    def forward(self, rgb, lift_rgb, gamma_rgb, gain_rgb):
        lifted = rgb + lift_rgb
        gapped = torch.where(lifted > 0, lifted ** gamma_rgb, lifted)
        out = gapped * gain_rgb
        return torch.clamp(out, 0.0, 1.0)
