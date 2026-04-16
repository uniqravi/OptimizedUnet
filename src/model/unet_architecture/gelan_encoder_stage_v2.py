"""
GELAN Encoder Stage V2 with Configurable Depth via Residual Blocks.

V2 improvements:
- Adds configurable number of DepthwiseResBlock3D (num_res_blocks parameter)
- Better gradient flow through residual connections
- Maintains GELAN multi-scale feature extraction with SPP

Architecture:
    Input → DepthWiseSeparableConv3D → [DepthwiseResBlock3D × num_res_blocks] → GLENBlock3D → Output
"""

import math
import torch
from torch import nn
import sys
from pathlib import Path

# Add the parent directory to the path to import network_building_block modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.depthwise_res_block import DepthwiseResBlock3D
from model.network_building_block.gelan_net import GLENBlock3D


class GLENEncoderStageWithRes(nn.Module):
    """
    GELAN encoder with res blocks stage with configurable depth via residual blocks.

    Architecture:
    1. DepthWiseSeparableConv3D: Initial feature extraction (with optional downsampling)
    2. [DepthwiseResBlock3D × num_res_blocks]: Adds depth with residual connections
    3. GLENBlock3D: Multi-scale feature extraction with SPP and CSP architecture

    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels
        stride (int): Stride for downsampling. Default is 1 (no downsampling)
        split_ratio (float): Channel split ratio for GLENBlock3D CSP. Default is 0.5
        kernel_size (int): Kernel size for depthwise conv. Default is 3
        num_res_blocks (int): Number of residual blocks to add. Default is 2
                             - 1 block = +2 conv layers (total 3-4 layers/stage)
                             - 2 blocks = +4 conv layers (total 5-6 layers/stage)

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
        split_ratio: float = 0.5,
        kernel_size: int = 3,
        num_res_blocks: int = 2,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        # Store parameters
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.split_ratio = split_ratio
        self.kernel_size = kernel_size
        self.num_res_blocks = num_res_blocks

        # Calculate padding to maintain spatial dimensions when stride=1
        padding = kernel_size // 2

        # 1. Depthwise Separable Convolution for initial feature extraction
        #    Supports stride for downsampling
        self.dw_conv = DepthWiseSeparableConv3D(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride
        )

        # 2. Residual blocks for added depth 
        #    Number of blocks is configurable via num_res_blocks parameter
        self.res_blocks = nn.ModuleList([
            DepthwiseResBlock3D(
                in_channels=out_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
            )
            for _ in range(num_res_blocks)
        ])

        # 3. GELAN block for multi-scale feature extraction with SPP
        #    Applied after convolutions to capture multi-scale spatial features
        self.gelan_block = GLENBlock3D(
            in_channels=out_ch,
            out_channels=out_ch,
            split_ratio=split_ratio
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the GELAN encoder with res blocks stage.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_ch, D, H, W)

        Returns:
            torch.Tensor: Output tensor of shape (B, out_ch, D', H', W')
                         where D', H', W' depend on stride
        """
        # Step 1: Apply depthwise separable convolution (with optional downsampling)
        x = self.dw_conv(x)

        # Step 2: Apply residual blocks sequentially for added depth 
        for res_block in self.res_blocks:
            x = res_block(x)

        # Step 3: Apply multi-scale feature extraction (GELAN with SPP)
        x = self.gelan_block(x)

        return x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for GLENEncoderStageWithRes.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. DepthWiseSeparableConv3D: Depthwise + Pointwise
            2. [DepthwiseResBlock3D × num_res_blocks]: Each has 2 × DepthWiseSeparableConv3D
            3. GLENBlock3D: CSP + SPP multi-scale features
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. FLOPs for initial depthwise separable convolution
        dw_conv_flops = self.dw_conv.calculate_flops(input_shape)

        # 2. Calculate output shape after initial convolution (for res blocks)
        padding = self.kernel_size // 2
        d_out = (d_in + 2 * padding - self.kernel_size) // self.stride + 1
        h_out = (h_in + 2 * padding - self.kernel_size) // self.stride + 1
        w_out = (w_in + 2 * padding - self.kernel_size) // self.stride + 1

        # Shape after initial conv: (B, out_ch, d_out, h_out, w_out)
        conv_output_shape = (batch, self.out_ch, d_out, h_out, w_out)

        # 3. FLOPs for residual blocks (num_res_blocks × 2 × depthwise sep conv each)
        res_blocks_flops = self.num_res_blocks * 2 * self.dw_conv.calculate_flops(conv_output_shape)

        # 4. FLOPs for GELAN block
        gelan_flops = self.gelan_block.calculate_flops(conv_output_shape)

        total_flops = dw_conv_flops + res_blocks_flops + gelan_flops

        return total_flops
