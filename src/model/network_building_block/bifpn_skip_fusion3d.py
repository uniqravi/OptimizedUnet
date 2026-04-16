import torch
import torch.nn as nn
import torch.nn.functional as F

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D

class BiFPNWeightedAdd3D(nn.Module):
    """
    Weighted skip fusion: keeps channels at C (no concat explosion).
    Assumes x_up and x_skip have same channel count (C).
    """
    def __init__(self, ch: int, use_refine: bool = False, eps: float = 1e-4):
        super().__init__()
        self.ch = ch
        self.eps = eps
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32))

        # Optional cheap refine (anisotropic kernel works well for MRI spacing)
        self.refine = (
            DepthWiseSeparableConv3D(
                in_channels=ch, out_channels=ch,
                kernel_size=(1,3,3), padding=(0,1,1),
                stride=1, linear_bottleneck=True
            )
            if use_refine else nn.Identity()
        )

    def forward(self, x_up: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        w = F.relu(self.w)
        denom = w[0] + w[1] + self.eps
        y = (w[0] * x_up + w[1] * x_skip) / denom
        return self.refine(y)