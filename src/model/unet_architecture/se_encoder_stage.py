import torch
from torch import nn
import sys
from pathlib import Path

# Add the parent directory to the path to import network_building_block modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.se_net import SqueezeExtensionBlock3D
from model.nas.nas_helper import (
    Shape5D,
    _int_scale_or_tuple_3t,
    ensure_tuple3,
    conv3d_output_shape,
    conv3d_flops,
    squeeze_excitation_flops,
)


class SeEncoderStage(nn.Module):
    """
    A single encoder stage that combines:
    1. DepthWiseSeparableConv3D: Efficient spatial feature extraction
    2. SqueezeExtensionBlock3D: Channel-wise attention mechanism

    This stage can be used with or without striding for down sampling.

    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels
        stride (int): Stride for down-sampling. Default is 1 (no down-sampling)
        reduction_ratio (int): Channel reduction ratio for SE block. Default is 16
        kernel_size (int): Kernel size for depthwise conv. Default is 3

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
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        # Store parameters for FLOPs calculation
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.reduction_ratio = reduction_ratio
        self.kernel_size = kernel_size

        # Calculate padding to maintain spatial dimensions when stride=1
        padding = kernel_size // 2

        # Depthwise Separable Convolution for efficient feature extraction
        # Supports stride for downsampling
        self.dw_conv = DepthWiseSeparableConv3D(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride
        )

        # Squeeze-and-Excitation block for channel attention
        # Applied after the convolution to recalibrate channel responses
        self.se_block = SqueezeExtensionBlock3D(
            in_channels=out_ch,
            reduction_ratio=reduction_ratio
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder stage.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_ch, D, H, W)

        Returns:
            torch.Tensor: Output tensor of shape (B, out_ch, D', H', W')
                         where D', H', W' depend on stride
        """
        # Step 1: Apply depthwise separable convolution
        x = self.dw_conv(x)

        # Step 2: Apply channel-wise attention (SE block)
        x = self.se_block(x)

        return x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for SeEncoderStage.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. DepthWiseSeparableConv3D: Depthwise + Pointwise + SE
            2. SqueezeExtensionBlock3D: Channel attention mechanism

        Note: The SE block operates on the output of the convolution,
              so its input shape is the conv output shape.
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. FLOPs for depthwise separable convolution (includes SE)
        dw_conv_flops = self.dw_conv.calculate_flops(input_shape)

        # 2. Calculate output shape after convolution (for SE block)
        # Output dimensions depend on stride
        padding = self.kernel_size // 2
        d_out = (d_in + 2 * padding - self.kernel_size) // self.stride + 1
        h_out = (h_in + 2 * padding - self.kernel_size) // self.stride + 1
        w_out = (w_in + 2 * padding - self.kernel_size) // self.stride + 1

        # Shape after conv: (B, out_ch, d_out, h_out, w_out)
        conv_output_shape = (batch, self.out_ch, d_out, h_out, w_out)

        # 3. FLOPs for SE block
        se_flops = self.se_block.calculate_flops(conv_output_shape)

        total_flops = dw_conv_flops + se_flops

        return total_flops
