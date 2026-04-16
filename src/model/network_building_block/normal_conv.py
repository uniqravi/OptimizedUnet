import torch.nn as nn

from utils.type_utils import int_scale_or_tuple_3t


class StandardConv3DBlock(nn.Sequential):
    """
    Standard 3D Convolution Block.

    This block consists of:
    1. Conv3d - Standard 3D convolution
    2. BatchNorm3d - Batch normalization
    3. PReLU - Parametric ReLU activation

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Size of the convolving kernel. Default: 3
        padding (int): Padding added to all sides. Default: 1
        stride (int): Stride of the convolution. Default: 1

    Input shape: (B, in_channels, D, H, W)
    Output shape:
        - If stride=1: (B, out_channels, D, H, W)
        - If stride=2: (B, out_channels, D//2, H//2, W//2)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int_scale_or_tuple_3t = 3,
        padding: int_scale_or_tuple_3t = 1,
        stride: int_scale_or_tuple_3t = 1
    ):
        # Store parameters for FLOPs calculation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding, padding)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)

        super().__init__(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm3d(out_channels),
            nn.PReLU()
        )

    def forward(self, x):
        """
        Forward pass through standard convolution block.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_channels, D, H, W)

        Returns:
            torch.Tensor: Output tensor of shape (B, out_channels, D', H', W')
        """
        return super().forward(x)

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for standard 3D convolution.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            Standard 3D Conv: K_d × K_h × K_w × C_in × C_out × D_out × H_out × W_out

        Note: This is a standard convolution where each output channel uses
              all input channels, unlike depthwise separable convolutions.
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # Calculate output spatial dimensions
        # Output_dim = floor((Input_dim + 2*padding - kernel_size) / stride) + 1
        d_out = (d_in + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        h_out = (h_in + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        w_out = (w_in + 2 * self.padding[2] - self.kernel_size[2]) // self.stride[2] + 1

        # Standard 3D convolution FLOPs
        # For each output position:
        # - We have a K_d × K_h × K_w × C_in receptive field
        # - We compute C_out output channels
        # - Total positions: D_out × H_out × W_out
        conv_flops = (
            self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] *
            self.in_channels * self.out_channels *
            d_out * h_out * w_out
        )

        return conv_flops