"""
ChannelDepth Encoder Stage V2 with Configurable Depth via Residual Blocks.

V2 improvements:
- Adds configurable number of DepthwiseResBlock3D (num_res_blocks parameter)
- Better gradient flow through residual connections
- Maintains ChannelDepth attention mechanism

Architecture:
    Input → DepthWiseSeparableConv3D → [DepthwiseResBlock3D × num_res_blocks] → ChannelDepthAttention → Output
"""

import torch
from torch import nn
import sys
from pathlib import Path

# Add the parent directory to the path to import network_building_block modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.depthwise_res_block import DepthwiseResBlock3D
from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D


class ChannelDepthEncoderStageWithRes(nn.Module):
    """
    ChannelDepth encoder with res blocks stage with configurable depth via residual blocks.

    Architecture:
    1. DepthWiseSeparableConv3D: Initial feature extraction (with optional downsampling)
    2. [DepthwiseResBlock3D × num_res_blocks]: Adds depth with residual connections
    3. ChannelDepthWiseSEBlock3D: Combined channel and depth attention mechanism

    The ChannelDepthWiseSEBlock3D provides spatial attention along the depth axis
    while also performing channel recalibration, answering "what and where to look
    in 3D slices" - particularly useful for volumetric medical imaging.

    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels
        stride (int): Stride for down-sampling. Default is 1 (no down-sampling)
        reduction_ratio (int): Channel reduction ratio for attention. Default is 16
        depth_kernel (int): Kernel size for depth-wise mixing along D axis. Default is 3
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
        reduction_ratio: int = 16,
        depth_kernel: int = 3,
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
        self.reduction_ratio = reduction_ratio
        self.depth_kernel = depth_kernel
        self.kernel_size = kernel_size
        self.num_res_blocks = num_res_blocks

        # Calculate padding to maintain spatial dimensions when stride=1
        padding = kernel_size // 2

        # 1. Depth-wise Separable Convolution for initial feature extraction
        #    Supports stride for down-sampling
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

        # 3. Channel-Depth attention block for spatial and channel recalibration
        #    Squeezes H,W dimensions and performs attention over C and D axes
        #    Applied after convolutions to adaptively weight features
        self.channel_depth_attention = ChannelDepthWiseSEBlock3D(
            ch=out_ch,
            r=reduction_ratio,
            kd=depth_kernel
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the ChannelDepth encoder with res blocks stage.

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

        # Step 3: Apply channel-depth attention mechanism
        # This adaptively weights features based on both channel importance
        # and spatial location along the depth axis
        x = self.channel_depth_attention(x)

        return x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for ChannelDepthEncoderStageWithRes.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. DepthWiseSeparableConv3D: Depthwise + Pointwise
            2. [DepthwiseResBlock3D × num_res_blocks]: Each has 2 × DepthWiseSeparableConv3D
            3. ChannelDepthWiseSEBlock3D: Channel-depth attention mechanism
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

        # 4. FLOPs for channel-depth attention
        attention_flops = self.channel_depth_attention.calculate_flops(conv_output_shape)

        total_flops = dw_conv_flops + res_blocks_flops + attention_flops

        return total_flops
