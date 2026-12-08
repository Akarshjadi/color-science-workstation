import torch
import torch.nn as nn

class FinalTrimNode(nn.Module):
    """Differentiable final trim (purely functional)."""
    
    def forward(self, rgb, global_sat, tonal_trim, neutral_corr):
        luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        out = luma.unsqueeze(-1) + (rgb - luma.unsqueeze(-1)) * global_sat
        out = out + tonal_trim + neutral_corr
        return torch.clamp(out, 0.0, 1.0)
