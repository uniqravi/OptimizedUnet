import torch
from torch import nn
import sys
from pathlib import Path

# Add the parent directory to the path to import network_building_block modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D


class ChannelDepthEncoderStage(nn.Module):
    """
    A single encoder stage that combines:
    1. DepthWiseSeparableConv3D: Efficient spatial feature extraction
    2. ChannelDepthWiseSEBlock3D: Combined channel and depth attention mechanism

    This stage can be used with or without striding for down-sampling.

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

    Input shape: (B, in_ch, D, H, W)
    Output shape:
        - If stride=1: (B, out_ch, D, H, W)
        - If stride=2: (B, out_ch, D//2, H//2, W//2)

    Example:
        >>> stage = ChannelDepthEncoderStage(in_ch=4, out_ch=8, stride=2)
        >>> x = torch.randn(1, 4, 128, 448, 448)
        >>> out = stage(x)
        >>> print(out.shape)  # torch.Size([1, 8, 64, 224, 224])
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        reduction_ratio: int = 16,
        depth_kernel: int = 3,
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
        self.depth_kernel = depth_kernel
        self.kernel_size = kernel_size

        # Calculate padding to maintain spatial dimensions when stride=1
        padding = kernel_size // 2

        # Depth-wise Separable Convolution for efficient feature extraction
        # Supports stride for down-sampling
        self.dw_conv = DepthWiseSeparableConv3D(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride
        )

        # Channel-Depth attention block for spatial and channel recalibration
        # Squeezes H,W dimensions and performs attention over C and D axes
        # Applied after the convolution to adaptively weight features
        self.channel_depth_attention = ChannelDepthWiseSEBlock3D(
            ch=out_ch,
            r=reduction_ratio,
            kd=depth_kernel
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
        # Step 1: Apply depthwise separable convolution (with optional stride)
        x = self.dw_conv(x)

        # Step 2: Apply channel-depth attention mechanism
        # This adaptively weights features based on both channel importance
        # and spatial location along the depth axis
        x = self.channel_depth_attention(x)

        return x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for ChannelDepthEncoderStage.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. DepthWiseSeparableConv3D: Depthwise + Pointwise convolution
            2. ChannelDepthWiseSEBlock3D: Channel-depth attention mechanism

        Note: The attention block operates on the output of the convolution,
              so its input shape is the conv output shape.
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. FLOPs for depthwise separable convolution
        dw_conv_flops = self.dw_conv.calculate_flops(input_shape)

        # 2. Calculate output shape after convolution (for attention block)
        # Output dimensions depend on stride
        padding = self.kernel_size // 2
        d_out = (d_in + 2 * padding - self.kernel_size) // self.stride + 1
        h_out = (h_in + 2 * padding - self.kernel_size) // self.stride + 1
        w_out = (w_in + 2 * padding - self.kernel_size) // self.stride + 1

        # Shape after conv: (B, out_ch, d_out, h_out, w_out)
        conv_output_shape = (batch, self.out_ch, d_out, h_out, w_out)

        # 3. FLOPs for channel-depth attention
        attention_flops = self.channel_depth_attention.calculate_flops(conv_output_shape)

        total_flops = dw_conv_flops + attention_flops

        return total_flops
