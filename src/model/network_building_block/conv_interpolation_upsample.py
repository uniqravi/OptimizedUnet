"""
Conv + Interpolation Upsample Module

Combines channel projection, trilinear interpolation, and refinement convolution
for learnable upsampling in decoder stages.
"""
from typing import Any, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


StrideType = Union[int, Tuple[int, int, int]]


def _ensure_tuple3(value: StrideType) -> Tuple[int, int, int]:
    """Convert stride to 3-tuple format."""
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError(f"Expected triple stride, got {value}.")
        return tuple(int(v) for v in value)
    ivalue = int(value)
    return (ivalue, ivalue, ivalue)


class ConvInterpolationUpsample(nn.Module):
    """
    Conv + Interpolation Upsample block for 3D decoder stages.

    This module combines:
    1. 1×1×1 channel projection (reduce/expand channels)
    2. Trilinear interpolation (spatial upsampling)
    3. 3×3×3 refinement convolution (smooth upsampled features)

    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels
        stride (int or tuple): Upsampling stride. If int, same for all dimensions.
                               If tuple, per-dimension stride (e.g., (2,2,2) or (1,2,2))
        kernel_size (int): Kernel size for refinement conv. Default: 3

    Input shape: (B, in_ch, D, H, W)
    Output shape:
        - If stride=2: (B, out_ch, D*2, H*2, W*2)
        - If stride=(1,2,2): (B, out_ch, D, H*2, W*2)

    Example:
        >>> upsample = ConvInterpolationUpsample(in_ch=128, out_ch=64, stride=2)
        >>> x = torch.randn(1, 128, 16, 16, 16)
        >>> out = upsample(x)
        >>> print(out.shape)  # torch.Size([1, 64, 32, 32, 32])
    """

    def __init__(self, in_ch: int, out_ch: int, stride: StrideType, kernel_size: int = 3) -> None:
        super().__init__()
        stride_tuple = _ensure_tuple3(stride)
        self.scale_factor = tuple(float(v) for v in stride_tuple)
        self.mode = "trilinear"
        padding = kernel_size // 2

        # 1×1×1 channel projection
        self.proj = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.PReLU(out_ch)

        # Refinement convolution after interpolation
        self.refine = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.PReLU(out_ch),
        )

    def forward(
        self,
        x: torch.Tensor,
        target_shape: Tuple[int, int, int] | None = None,
        **_: Any,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_ch, D, H, W)
            target_shape (tuple, optional): Target spatial shape (D', H', W').
                                           If provided, interpolate to this exact size.
                                           If None, use scale_factor from stride.
            **_: Additional keyword arguments (ignored, for compatibility)

        Returns:
            torch.Tensor: Upsampled tensor of shape (B, out_ch, D', H', W')
        """
        # Channel projection
        x = self.proj(x)
        x = self.act(self.norm(x))

        # Spatial upsampling via interpolation
        if target_shape is not None:
            x = F.interpolate(x, size=target_shape, mode=self.mode, align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode, align_corners=False)

        # Refinement convolution
        return self.refine(x)
