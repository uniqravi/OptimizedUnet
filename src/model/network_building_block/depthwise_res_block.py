"""
Depthwise Separable Residual Block for 3D Medical Image Segmentation.

This module provides a residual block built from depthwise-separable convolutions,
offering parameter efficiency while maintaining representational capacity.
"""

import torch
import torch.nn as nn
from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D


class DepthwiseResBlock3D(nn.Module):
    """
    Residual block built from 2 depthwise-separable conv blocks.

    Architecture:
        x → DWConv3D → DWConv3D → +shortcut → PReLU

    Features:
    - Uses existing DepthWiseSeparableConv3D (DW + PW + BN + PReLU)
    - Shortcut is identity if in_ch == out_ch, else 1×1×1 conv
    - Pre-activation residual design for better gradient flow

    This block provides depth to the network while maintaining parameter efficiency
    through depthwise-separable convolutions (~9× fewer parameters vs standard conv).

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Kernel size for depthwise convolutions (default: 3)

    Shape:
        - Input: (B, in_channels, D, H, W)
        - Output: (B, out_channels, D, H, W)

    Example:
        >>> block = DepthwiseResBlock3D(64, 128)
        >>> x = torch.randn(2, 64, 32, 64, 64)
        >>> out = block(x)  # (2, 128, 32, 64, 64)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2

        # Two depthwise-separable conv layers
        self.conv1 = DepthWiseSeparableConv3D(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=1,
        )
        self.conv2 = DepthWiseSeparableConv3D(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=1,
        )

        # Shortcut connection
        # If channel dims change, project shortcut with 1×1×1 conv
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        # Final activation
        self.act = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.

        Args:
            x: Input tensor (B, in_channels, D, H, W)

        Returns:
            Output tensor (B, out_channels, D, H, W)
        """
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity  # Residual connection
        out = self.act(out)
        return out
