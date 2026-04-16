"""
SE Encoder Stage with Residual Blocks for Added Depth.

Improvements over base SE encoder:
- Adds configurable number of DepthwiseResBlock3D (num_res_blocks parameter)
- Better gradient flow through residual connections
- Maintains SE attention mechanism

Architecture:
    Input → DepthWiseSeparableConv3D → [DepthwiseResBlock3D × num_res_blocks] → SE Block → Output
"""

import torch
from torch import nn
import sys
from pathlib import Path

# Add the parent directory to the path to import network_building_block modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.depthwise_res_block import DepthwiseResBlock3D
from model.network_building_block.se_net import SqueezeExtensionBlock3D


class SeEncoderStageWithRes(nn.Module):
    """
    SE encoder/decoder stage with configurable depth via residual blocks.

    Architecture (Encoder mode, is_encoder=True):
    1. DepthWiseSeparableConv3D: Initial feature extraction with downsampling
    2. [DepthwiseResBlock3D × num_res_blocks]: Adds depth with residual connections
    3. SqueezeExtensionBlock3D: Channel-wise attention mechanism

    Architecture (Decoder mode, is_encoder=False):
    1. [Skip initial conv - upsampling done outside]
    2. [DepthwiseResBlock3D × num_res_blocks]: Adds depth (first block handles channel change)
    3. SqueezeExtensionBlock3D: Channel-wise attention mechanism

    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels
        stride (int): Stride for down-sampling. Default is 1 (no down-sampling)
        reduction_ratio (int): Channel reduction ratio for SE block. Default is 16
        kernel_size (int): Kernel size for depthwise conv. Default is 3
        num_res_blocks (int): Number of residual blocks to add. Default is 2
                             - 1 block = +2 conv layers (total 3-4 layers/stage)
                             - 2 blocks = +4 conv layers (total 5-6 layers/stage)
        is_encoder (bool): If True, use initial DWSepConv for downsampling (encoder).
                          If False, skip initial conv (decoder - upsampling done outside).
                          Default is True.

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
        reduction_ratio: int = 16,
        kernel_size: int = 3,
        num_res_blocks: int = 2,
        is_encoder: bool = True,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        # Store parameters
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.reduction_ratio = reduction_ratio
        self.kernel_size = kernel_size
        self.num_res_blocks = num_res_blocks
        self.is_encoder = is_encoder

        # Calculate padding to maintain spatial dimensions when stride=1
        padding = kernel_size // 2

        # 1. Initial convolution (ONLY for encoder, skip for decoder)
        if is_encoder:
            # Encoder: Use DWSepConv with stride for downsampling
            self.dw_conv = DepthWiseSeparableConv3D(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                padding=padding,
                stride=stride
            )
        else:
            # Decoder: No initial conv (upsampling done outside)
            self.dw_conv = None

        # 2. Residual blocks for added depth
        #    First ResBlock in decoder handles channel change (in_ch → out_ch)
        self.res_blocks = nn.ModuleList()

        for i in range(num_res_blocks):
            # First ResBlock in decoder mode handles channel mismatch
            if i == 0 and not is_encoder:
                self.res_blocks.append(
                    DepthwiseResBlock3D(
                        in_channels=in_ch,   # e.g., 640 from concat
                        out_channels=out_ch, # e.g., 320 target
                        kernel_size=kernel_size,
                    )
                )
            else:
                # Subsequent blocks or all encoder blocks: maintain out_ch
                self.res_blocks.append(
                    DepthwiseResBlock3D(
                        in_channels=out_ch,
                        out_channels=out_ch,
                        kernel_size=kernel_size,
                    )
                )

        # 3. Squeeze-and-Excitation block for channel attention
        #    Applied after convolutions to recalibrate channel responses
        self.se_block = SqueezeExtensionBlock3D(
            in_channels=out_ch,
            reduction_ratio=reduction_ratio
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the SE encoder/decoder stage with residual blocks.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_ch, D, H, W)

        Returns:
            torch.Tensor: Output tensor of shape (B, out_ch, D', H', W')
                         where D', H', W' depend on stride
        """
        # Step 1: Apply depthwise separable convolution (ONLY if encoder mode)
        if self.is_encoder:
            x = self.dw_conv(x)
        # Decoder mode: skip initial conv, go directly to residual blocks

        # Step 2: Apply residual blocks sequentially for added depth
        for res_block in self.res_blocks:
            x = res_block(x)

        # Step 3: Apply channel-wise attention (SE block)
        x = self.se_block(x)

        return x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for SeEncoderStageWithRes.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. DepthWiseSeparableConv3D: Depthwise + Pointwise
            2. [DepthwiseResBlock3D × num_res_blocks]: Each has 2 × DepthWiseSeparableConv3D
            3. SqueezeExtensionBlock3D: Channel attention mechanism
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
        # Each DepthwiseResBlock3D has 2 DepthWiseSeparableConv3D
        res_blocks_flops = self.num_res_blocks * 2 * self.dw_conv.calculate_flops(conv_output_shape)

        # 4. FLOPs for SE block
        se_flops = self.se_block.calculate_flops(conv_output_shape)

        total_flops = dw_conv_flops + res_blocks_flops + se_flops

        return total_flops
