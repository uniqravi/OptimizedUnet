import torch.nn as nn

from utils.type_utils import int_scale_or_tuple_3t


class DepthWiseSeparableConv3D(nn.Module):
    """
    3D Depth-wise Separable Convolution Block with Linear Bottleneck.

    Following MobileNetV2/V3 design: Removes activation after pointwise projection
    to prevent information loss during channel dimension changes.

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Size of the convolving kernel. Default: 3
        padding (int): Padding added to all sides. Default: 1
        stride (int): Stride of the convolution. Default: 1
        linear_bottleneck (bool): If True, no activation after pointwise conv. Default: True
                                  Set to False to restore old behavior with activation.

    Architecture:
        - With linear_bottleneck=True (default, MobileNetV2 style):
          Depthwise → BN → PReLU → Pointwise → BN (NO activation)
        - With linear_bottleneck=False (old behavior):
          Depthwise → BN → PReLU → Pointwise → BN → PReLU

    Input shape: (B, in_channels, D, H, W)
    Output shape:
        - If stride=1: (B, out_channels, D, H, W)
        - If stride=2: (B, out_channels, D//2, H//2, W//2)
    """

    def __init__(self, in_channels:int,
                 out_channels:int,
                 kernel_size: int_scale_or_tuple_3t=3,
                 padding: int_scale_or_tuple_3t=0,
                 stride: int_scale_or_tuple_3t=1,
                 linear_bottleneck: bool=False):
        super().__init__()

        # Store parameters for FLOPs calculation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding, padding)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.linear_bottleneck = linear_bottleneck

        # This block consists of two main parts, executed sequentially.
        layers = [
            # --- 1. Depth-wise Convolution ---
            # This convolution acts on each input channel independently.
            # `groups=in_channels` is the key parameter that makes this a depth-wise convolution.
            # It performs spatial filtering across the (Depth, Height, Width) dimensions for each channel.
            # The stride parameter is applied here to downsample the spatial dimensions if needed.
            nn.Conv3d(in_channels, in_channels, kernel_size=kernel_size,
                      stride=stride, padding=padding, groups=in_channels, bias=False),
            nn.BatchNorm3d(in_channels),  # 3D Batch Normalization
            nn.PReLU(),

            # --- 2. Point-wise Convolution ---
            # This is a standard 1x1x1 convolution. Its purpose is to combine the features
            # that were processed independently by the depth-wise step. It mixes information across channels.
            # No stride here - spatial-down sampling already happened in the depth-wise step.
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
        ]

        # Linear bottleneck: No activation after pointwise projection (MobileNetV2/V3 style)
        # Prevents information loss when projecting between channel dimensions
        if not linear_bottleneck:
            layers.append(nn.PReLU())

        self.depth_wise_separable_conv = nn.Sequential(*layers)

    def forward(self, x):
        # The forward pass simply pushes the input tensor through the sequential module.
        return self.depth_wise_separable_conv(x)

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for depth-wise separable convolution.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. Depth-wise conv: K_d × K_h × K_w × C_in × D_out × H_out × W_out
            2. Point-wise conv: C_in × C_out × D_out × H_out × W_out
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # Calculate output spatial dimensions
        # Output_dim = floor((Input_dim + 2*padding - kernel_size) / stride) + 1
        d_out = (d_in + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        h_out = (h_in + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        w_out = (w_in + 2 * self.padding[2] - self.kernel_size[2]) // self.stride[2] + 1

        # 1. Depth-wise convolution FLOPs
        # Each input channel has its own K×K×K kernel
        # Operations per position: K_d × K_h × K_w (multiply-add = 2 ops, but we count as 1 FLOP)
        # Total positions: C_in × D_out × H_out × W_out
        depth_wise_flops = (
            self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] *
            self.in_channels *
            d_out * h_out * w_out
        )

        # 2. Point-wise convolution FLOPs (1×1×1 conv)
        # For each output position and each output channel, we do C_in multiplications
        # Total positions: D_out × H_out × W_out
        # Output channels: C_out
        point_wise_flops = (
            self.in_channels * self.out_channels *
            d_out * h_out * w_out
        )

        total_flops = depth_wise_flops + point_wise_flops

        return total_flops