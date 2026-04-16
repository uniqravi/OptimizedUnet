"""
Dense Encoder Stage for 3D U-Net.

Combines strided downsampling with dense block feature extraction.
Follows the same interface as SeEncoderStage: (in_ch, out_ch, stride).

Architecture:
    DepthWiseSeparableConv3D(in_ch → in_ch, stride)   # spatial downsampling
    → DenseBlock3D(in_ch, growth_rate, num_layers)     # dense feature extraction
    → DenseTransition3D(in_ch + L*k → out_ch)          # channel compression
"""

import torch
from torch import nn

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.dense_block import DenseBlock3D, DenseTransition3D


class DenseEncoderStage(nn.Module):
    """
    Encoder stage using dense connectivity for parameter-efficient feature extraction.

    Args:
        in_ch: Number of input channels
        out_ch: Number of output channels
        stride: Stride for spatial downsampling. Default: 1
        growth_rate: New channels per dense layer. Default: 12
        num_layers: Number of dense layers. Default: 3
        kernel_size: Kernel size for initial DWSepConv. Default: 3

    Input shape: (B, in_ch, D, H, W)
    Output shape:
        - If stride=1: (B, out_ch, D, H, W)
        - If stride=2: (B, out_ch, D//2, H//2, W//2)
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        growth_rate: int = 12,
        num_layers: int = 3,
        kernel_size: int = 3,
        *args,
        **kwargs
    ):
        super().__init__()

        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.growth_rate = growth_rate
        self.num_layers = num_layers
        self.kernel_size = kernel_size

        padding = kernel_size // 2

        # 1. Spatial downsampling (strided depthwise separable conv)
        self.downsample = DepthWiseSeparableConv3D(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
        )

        # 2. Dense feature extraction
        self.dense_block = DenseBlock3D(
            in_channels=in_ch,
            growth_rate=growth_rate,
            num_layers=num_layers,
        )

        # 3. Channel compression: dense_block output → out_ch
        dense_out_ch = in_ch + num_layers * growth_rate
        self.transition = DenseTransition3D(
            in_channels=dense_out_ch,
            out_channels=out_ch,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_ch, D, H, W)
        Returns:
            (B, out_ch, D', H', W')
        """
        x = self.downsample(x)
        x = self.dense_block(x)
        x = self.transition(x)
        return x

    def calculate_flops(self, input_shape):
        """
        Args:
            input_shape: (B, C, D, H, W)
        Returns:
            int: Total FLOPs
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. Downsample FLOPs
        ds_flops = self.downsample.calculate_flops(input_shape)

        # 2. Calculate spatial dims after downsample
        padding = self.kernel_size // 2
        d_out = (d_in + 2 * padding - self.kernel_size) // self.stride + 1
        h_out = (h_in + 2 * padding - self.kernel_size) // self.stride + 1
        w_out = (w_in + 2 * padding - self.kernel_size) // self.stride + 1
        ds_output_shape = (batch, self.in_ch, d_out, h_out, w_out)

        # 3. Dense block FLOPs
        dense_flops = self.dense_block.calculate_flops(ds_output_shape)

        # 4. Transition FLOPs
        dense_out_ch = self.in_ch + self.num_layers * self.growth_rate
        transition_input_shape = (batch, dense_out_ch, d_out, h_out, w_out)
        transition_flops = self.transition.calculate_flops(transition_input_shape)

        return ds_flops + dense_flops + transition_flops
