import torch
from torch import nn
import sys
from pathlib import Path

# Add the parent directory to the path to import network_building_block modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.network_building_block.dw_sep_conv_transpose import DepthWiseSeparableConvTranspose3D
from model.network_building_block.gelan_net import GLENBlock3D
from model.nas.nas_helper import Shape5D, _int_scale_or_tuple_3t


class GLENDecoderStage(nn.Module):
    """
    A single decoder stage that combines:
    1. DepthWiseSeparableConvTranspose3D: Efficient upsampling
    2. GLENBlock3D: GELAN block with CSP + SPP for multi-scale features

    This is the decoder counterpart to GLENEncoderStage.
    Skip connections will be handled at the SuperNet level.

    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels
        stride (int): Stride for upsampling. Default is 2 (2x upsampling)
        split_ratio (float): Channel split ratio for CSP. Default is 0.5
        kernel_size (int): Kernel size for transpose conv. Default is 2

    Input shape: (B, in_ch, D, H, W)
    Output shape:
        - If stride=2: (B, out_ch, D*2, H*2, W*2)
        - If stride=1: (B, out_ch, D, H, W)

    Example:
        >>> decoder = GLENDecoderStage(in_ch=64, out_ch=32, stride=2)
        >>> x = torch.randn(1, 64, 16, 56, 56)
        >>> out = decoder(x)
        >>> print(out.shape)  # torch.Size([1, 32, 32, 112, 112])
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 2,
        split_ratio: float = 0.5,
        kernel_size: int = 2,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        # Store parameters for FLOPs calculation
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.split_ratio = split_ratio
        self.kernel_size = kernel_size

        # Depthwise Separable Transpose Convolution for efficient upsampling
        # Supports stride for upsampling (stride=2 doubles spatial dimensions)
        self.dw_transpose = DepthWiseSeparableConvTranspose3D(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            output_padding=0
        )

        # GELAN block with CSP and SPP for multi-scale feature extraction
        # Applied after upsampling to refine features at multiple scales
        self.gelan_block = GLENBlock3D(
            in_channels=out_ch,
            out_channels=out_ch,
            split_ratio=split_ratio
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the decoder stage.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_ch, D, H, W)

        Returns:
            torch.Tensor: Output tensor of shape (B, out_ch, D', H', W')
                         where D', H', W' depend on stride
        """
        # Step 1: Apply depthwise separable transpose convolution (upsampling)
        x = self.dw_transpose(x)

        # Step 2: Apply GELAN block (CSP + SPP for multi-scale features)
        x = self.gelan_block(x)

        return x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for GLENDecoderStage.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. DepthWiseSeparableConvTranspose3D: Pointwise + Depthwise transpose
            2. GLENBlock3D: CSP + SPP multi-scale features

        Note: The GELAN block operates on the output of the transpose conv,
              so its input shape is the upsampled output shape.
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. FLOPs for depthwise separable transpose convolution
        dw_transpose_flops = self.dw_transpose.calculate_flops(input_shape)

        # 2. Calculate output shape after transpose convolution (for GELAN block)
        # Formula: output = (input - 1) * stride - 2 * padding + kernel + output_padding
        # With padding=0 and output_padding=0:
        # output = (input - 1) * stride + kernel
        padding = 0
        output_padding = 0
        kernel_size = self.kernel_size if isinstance(self.kernel_size, int) else self.kernel_size
        stride = self.stride if isinstance(self.stride, int) else self.stride

        d_out = (d_in - 1) * stride - 2 * padding + kernel_size + output_padding
        h_out = (h_in - 1) * stride - 2 * padding + kernel_size + output_padding
        w_out = (w_in - 1) * stride - 2 * padding + kernel_size + output_padding

        # Shape after transpose conv: (B, out_ch, d_out, h_out, w_out)
        transpose_output_shape = (batch, self.out_ch, d_out, h_out, w_out)

        # 3. FLOPs for GELAN block
        gelan_flops = self.gelan_block.calculate_flops(transpose_output_shape)

        total_flops = dw_transpose_flops + gelan_flops

        return total_flops