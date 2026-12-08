"""NODE 02 — Contrast: Contrast, Pivot, 5-point luma curve."""
import torch
import torch.nn as nn

class ContrastNode(nn.Module):
    """Differentiable contrast node.
    
    Parameters:
    - contrast: [0.0, 2.0] (1.0 = neutral)
    - pivot: [0.0, 1.0] (0.435 = Resolve default)
    - luma_curve: 5-point vector [black, shadow, mid, highlight, white]
      Each in [0.0, 1.0], must be monotonic non-decreasing.
    """
    
    PARAM_BOUNDS = {
        "contrast": (0.0, 2.0),
        "pivot": (0.0, 1.0),
    }
    
    NEUTRAL = {
        "contrast": 1.0,
        "pivot": 0.435,
        "luma_curve": [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    
    CURVE_X_POSITIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    def __init__(self):
        super().__init__()
    
    def _apply_curve(self, x: torch.Tensor, curve_y: torch.Tensor) -> torch.Tensor:
        """Apply 5-point curve to luminance [0,1]."""
        # Bilinear interpolation between 5 points
        x = torch.clamp(x, 0.0, 1.0)
        y_out = torch.zeros_like(x)
        for i in range(4):
            x0, x1 = self.CURVE_X_POSITIONS[i], self.CURVE_X_POSITIONS[i+1]
            y0, y1 = curve_y[i], curve_y[i+1]
            # Weight: 1 in segment [x0, x1], linearly
            w = 1.0 - torch.abs(x - (x0+x1)/2.0) / ((x1-x0)/2.0 + 1e-8)
            w = torch.clamp(w, 0.0, 1.0)
            seg_y = y0 + (y1 - y0) * (x - x0) / (x1 - x0 + 1e-8)
            y_out = y_out + w * seg_y
        return y_out
    
    def forward(self, rgb: torch.Tensor,
                contrast: torch.Tensor,
                pivot: torch.Tensor,
                luma_curve: torch.Tensor) -> torch.Tensor:
        """Apply contrast to linear RGB.
        
        rgb: (..., 3) linear.
        luma_curve: tensor of 5 values [0,1].
        """
        out = rgb
        
        # Luminance (Rec.709 weights)
        luma = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        
        # Contrast around pivot
        new_luma = pivot + contrast * (luma - pivot)
        new_luma = torch.clamp(new_luma, 0.0, 1.0)
        
        # Apply 5-point curve
        new_luma = self._apply_curve(new_luma, luma_curve)
        
        # Scale channels by luminance ratio
        ratio = new_luma / (luma + 1e-7)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        out = out * ratio.unsqueeze(-1)
        
        return out
