import torch.nn as nn
from abc import ABC, abstractmethod

from utils.type_utils import int_scale_or_tuple_3t


class BaseDepthWiseUpsample3D(ABC, nn.Module):
    """
    Abstract base class for depthwise separable upsampling operations.

    All upsampling methods should inherit from this base class and implement
    the forward method.

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    @abstractmethod
    def forward(self, x):
        """
        Forward pass through the up-sampling layer.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_channels, D, H, W)

        Returns:
            torch.Tensor: Up-sampled tensor of shape (B, out_channels, D', H', W')
        """
        pass

    @staticmethod
    def create_depthwise_upsample(
        in_channels: int,
        out_channels: int,
        method: str = 'transpose',
        **kwargs
    ):
        """
        Factory method to create depthwise separable upsampling layer.

        This factory pattern allows easy switching between different upsampling
        methods while maintaining a consistent interface.

        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            method (str): Upsampling method. Options:
                - 'transpose': Use transposed convolution (learnable upsampling)
                             Order: Pointwise → Depthwise, BatchNorm
                - 'transpose_v2': Use V2 transposed convolution (configurable norm)
                                Order: Depthwise → Pointwise, configurable norm
                - 'interpolate': Use interpolation + conv (smoother, no artifacts)
            **kwargs: Additional method-specific arguments:
                For 'transpose':
                    - kernel_size (int): Default 2
                    - stride (int): Default 2
                    - padding (int): Default 0
                    - output_padding (int): Default 0
                For 'transpose_v2':
                    - kernel_size (int): Default 2
                    - stride (int): Default 2
                    - padding (int): Default 0
                    - output_padding (int): Default 0
                    - norm_type (str): 'batch' or 'instance' (default: 'instance')
                For 'interpolate':
                    - scale_factor (int): Default 2
                    - mode (str): Default 'trilinear'
                    - kernel_size (int): Default 3

        Returns:
            BaseDepthWiseUpsample3D: Upsampling layer instance

        Raises:
            ValueError: If unknown method is specified

        Example:
            # V1 transposed convolution (BatchNorm)
            up1 = BaseDepthWiseUpsample3D.create_depthwise_upsample(
                64, 32, method='transpose', stride=2
            )

            # V2 transposed convolution (InstanceNorm for batch_size=1)
            up2 = BaseDepthWiseUpsample3D.create_depthwise_upsample(
                64, 32, method='transpose_v2', stride=2, norm_type='instance'
            )

            # V2 transposed convolution (BatchNorm for batch_size>1)
            up3 = BaseDepthWiseUpsample3D.create_depthwise_upsample(
                64, 32, method='transpose_v2', stride=2, norm_type='batch'
            )

            # Interpolation
            up4 = BaseDepthWiseUpsample3D.create_depthwise_upsample(
                64, 32, method='interpolate', scale_factor=2
            )
        """
        if method == 'transpose':
            return DepthWiseSeparableConvTranspose3D(
                in_channels,
                out_channels,
                **kwargs
            )
        elif method == 'transpose_v2':
            return DepthWiseSeparableConvTranspose3DV2(
                in_channels,
                out_channels,
                **kwargs
            )
        elif method == 'interpolate':
            return DepthWiseSeparableUpsample3D(
                in_channels,
                out_channels,
                **kwargs
            )
        else:
            raise ValueError(
                f"Unknown upsampling method: '{method}'. "
                f"Choose 'transpose', 'transpose_v2', or 'interpolate'"
            )


class DepthWiseSeparableConvTranspose3D(BaseDepthWiseUpsample3D):
    """
    3D Depthwise Separable Transposed Convolution Block for upsampling.

    This is the decoder counterpart to DepthWiseSeparableConv3D.
    It efficiently upsamples feature maps by separating the operation into:
    1. Pointwise convolution (1×1×1) - Channel mixing first
    2. Depthwise transposed convolution - Spatial upsampling per channel

    Note: Unlike the encoder version, we do pointwise FIRST, then depthwise.
    This is because:
    - In encoder: spatial → channel (extract features then mix)
    - In decoder: channel → spatial (mix features then upsample)

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Size of the transposed convolving kernel. Default: 2
        stride (int): Stride of the transposed convolution. Default: 2 (2x upsampling)
        padding (int): Padding added to all sides. Default: 0
        output_padding (int): Additional size added to output. Default: 0

    Input shape: (B, in_channels, D, H, W)
    Output shape:
        - If stride=2: (B, out_channels, D*2, H*2, W*2)
        - If stride=1: (B, out_channels, D, H, W)

    Example:
        up-sample = DepthWiseSeparableConvTranspose3D(64, 32, stride=2)
        x = torch.randn(1, 64, 16, 56, 56)
        out = up-sample(x)
        print(out.shape)  # torch.Size([1, 32, 32, 112, 112])

    Benefits:
        - ~9× fewer parameters than standard ConvTranspose3d
        - Maintains up-sampling quality
        - Efficient gradient flow
        - Prevents checkerboard artifacts better than naive transpose conv
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int_scale_or_tuple_3t = 2,
        stride: int_scale_or_tuple_3t = 2,
        padding: int_scale_or_tuple_3t = 0,
        output_padding: int_scale_or_tuple_3t = 0
    ):
        super().__init__(in_channels, out_channels)

        # Store parameters for FLOPs calculation
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding, padding)
        self.output_padding = output_padding if isinstance(output_padding, tuple) else (output_padding, output_padding, output_padding)

        # This block consists of two main parts, executed sequentially.
        self.depth_wise_separable_conv_transpose = nn.Sequential(
            # --- 1. Point-wise Convolution (Channel Mixing FIRST) ---
            # Mix channels before up-sampling to reduce computational cost
            # This 1×1×1 convolution changes the number of channels
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.PReLU(),

            # --- 2. Depth-wise Transposed Convolution (Spatial Up-sampling) ---
            # This transposed convolution acts on each channel independently
            # `groups=out_channels` makes this depth-wise - each channel up-samples independently
            # This performs spatial up-sampling across (Depth, Height, Width) dimensions
            nn.ConvTranspose3d(
                out_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                groups=out_channels,  # Depth-wise: each channel processes independently
                bias=False
            ),
            nn.BatchNorm3d(out_channels),
            nn.PReLU()
        )

    def forward(self, x):
        """
        Forward pass through depth-wise separable transposed convolution.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_channels, D, H, W)

        Returns:
            torch.Tensor: Up-sampled tensor of shape (B, out_channels, D', H', W')
                         where spatial dimensions depend on stride
        """
        return self.depth_wise_separable_conv_transpose(x)

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for depthwise separable transposed convolution.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. Pointwise conv (1×1×1): C_in × C_out × D_in × H_in × W_in
            2. Depthwise transpose conv: K_d × K_h × K_w × C_out × D_out × H_out × W_out

        Note: For transposed convolution, output size formula is:
            output_dim = (input_dim - 1) * stride - 2 * padding + kernel_size + output_padding
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # Calculate output spatial dimensions for transposed convolution
        # Formula: output = (input - 1) * stride - 2 * padding + kernel + output_padding
        d_out = (d_in - 1) * self.stride[0] - 2 * self.padding[0] + self.kernel_size[0] + self.output_padding[0]
        h_out = (h_in - 1) * self.stride[1] - 2 * self.padding[1] + self.kernel_size[1] + self.output_padding[1]
        w_out = (w_in - 1) * self.stride[2] - 2 * self.padding[2] + self.kernel_size[2] + self.output_padding[2]

        # 1. Pointwise convolution FLOPs (1×1×1 conv)
        # Operates on input dimensions before upsampling
        # For each input position and each output channel, we do C_in multiplications
        pointwise_flops = (
            self.in_channels * self.out_channels *
            d_in * h_in * w_in
        )

        # 2. Depthwise transposed convolution FLOPs
        # Each output channel has its own K×K×K kernel
        # Operations per output position: K_d × K_h × K_w
        # Total output positions: C_out × D_out × H_out × W_out
        depthwise_transpose_flops = (
            self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] *
            self.out_channels *
            d_out * h_out * w_out
        )

        total_flops = pointwise_flops + depthwise_transpose_flops

        return total_flops


class DepthWiseSeparableUpsample3D(BaseDepthWiseUpsample3D):
    """
    Alternative upsampling approach using interpolation + depthwise separable conv.

    This method often produces smoother results than transposed convolution
    and avoids checkerboard artifacts. It uses:
    1. Trilinear interpolation for upsampling
    2. DepthWiseSeparableConv3D to refine the upsampled features

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        scale_factor (int or tuple): Upsampling factor. Default: 2
        mode (str): Interpolation mode. Default: 'trilinear'
        kernel_size (int): Kernel size for refinement conv. Default: 3

    Input shape: (B, in_channels, D, H, W)
    Output shape: (B, out_channels, D*scale, H*scale, W*scale)

    Example:
        >>> upsample = DepthWiseSeparableUpsample3D(64, 32, scale_factor=2)
        >>> x = torch.randn(1, 64, 16, 56, 56)
        >>> out = upsample(x)
        >>> print(out.shape)  # torch.Size([1, 32, 32, 112, 112])

    Benefits:
        - Smoother upsampling (no checkerboard artifacts)
        - More stable training
        - Better for medical imaging (preserves structure)
        - Still parameter-efficient with depthwise separable conv
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 2,
        mode: str = 'trilinear',
        kernel_size: int = 3
    ):
        super().__init__(in_channels, out_channels)

        self.scale_factor = scale_factor
        self.mode = mode

        # Upsample using interpolation
        self.upsample = nn.Upsample(
            scale_factor=scale_factor,
            mode=mode,
            align_corners=True if mode == 'trilinear' else None
        )

        # Refine upsampled features with depthwise separable convolution
        padding = kernel_size // 2
        self.refine = nn.Sequential(
            # Depthwise convolution
            nn.Conv3d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=in_channels,
                bias=False
            ),
            nn.BatchNorm3d(in_channels),
            nn.PReLU(),

            # Pointwise convolution
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.PReLU()
        )

    def forward(self, x):
        """
        Forward pass through interpolation-based up-sampling.

        Args:
            x (torch.Tensor): Input tensor of shape (B, in_channels, D, H, W)

        Returns:
            torch.Tensor: Up-sampled tensor of shape (B, out_channels, D*scale, H*scale, W*scale)
        """
        # Step 1: Up-sample using interpolation
        x = self.upsample(x)

        # Step 2: Refine with depth-wise separable convolution
        x = self.refine(x)

        return x


class DepthWiseSeparableConvTranspose3DV2(BaseDepthWiseUpsample3D):
    """
    Depthwise Separable Transposed Convolution with configurable normalization.

    This is the version used in NAS V2 supernet. Key differences from the standard version:
    1. Operation order: Depthwise FIRST → Pointwise (opposite of standard)
    2. Normalization: Configurable (BatchNorm or InstanceNorm)

    Architecture:
        Input (B, C_in, D, H, W)
        → DepthwiseTranspose (groups=C_in): (B, C_in, D*s, H*s, W*s)
        → Norm + PReLU
        → Pointwise 1×1×1 Conv: (B, C_out, D*s, H*s, W*s)
        → Norm + PReLU
        → Output

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Kernel size for transpose convolution (default: 2)
        stride: Upsampling factor (default: 2)
        padding: Padding (default: 0)
        output_padding: Output padding (default: 0)
        norm_type: Normalization type - "batch" or "instance" (default: "instance")
                   - "batch": Use BatchNorm3d (requires batch_size > 1)
                   - "instance": Use InstanceNorm3d (works with batch_size=1)

    Example:
        >>> # For batch_size=1 (NAS training)
        >>> upsample = DepthWiseSeparableConvTranspose3DV2(256, 128, stride=2, norm_type="instance")
        >>> x = torch.randn(1, 256, 8, 16, 16)
        >>> out = upsample(x)  # Shape: (1, 128, 16, 32, 32)

        >>> # For batch_size > 1 (Phase 2 training)
        >>> upsample = DepthWiseSeparableConvTranspose3DV2(256, 128, stride=2, norm_type="batch")
        >>> x = torch.randn(4, 256, 8, 16, 16)
        >>> out = upsample(x)  # Shape: (4, 128, 16, 32, 32)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int_scale_or_tuple_3t = 2,
        stride: int_scale_or_tuple_3t = 2,
        padding: int_scale_or_tuple_3t = 0,
        output_padding: int_scale_or_tuple_3t = 0,
        norm_type: str = "instance"  # "batch" or "instance"
    ):
        super().__init__(in_channels, out_channels)

        # Validate norm_type
        if norm_type not in ["batch", "instance"]:
            raise ValueError(f"norm_type must be 'batch' or 'instance', got '{norm_type}'")

        self.norm_type = norm_type

        # Store parameters
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding, padding)
        self.output_padding = output_padding if isinstance(output_padding, tuple) else (output_padding, output_padding, output_padding)

        # Choose normalization layer
        if norm_type == "batch":
            norm_layer_in = nn.BatchNorm3d(in_channels)
            norm_layer_out = nn.BatchNorm3d(out_channels)
        else:  # instance
            norm_layer_in = nn.InstanceNorm3d(in_channels, affine=True)
            norm_layer_out = nn.InstanceNorm3d(out_channels, affine=True)

        # Order: Depthwise transpose FIRST, then pointwise
        # This matches the V2 supernet architecture
        self.depth_wise_separable_conv_transpose = nn.Sequential(
            # 1. Depthwise Transposed Convolution (spatial upsampling FIRST)
            nn.ConvTranspose3d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                groups=in_channels,  # Depthwise: each channel independently
                bias=False
            ),
            norm_layer_in,
            nn.PReLU(in_channels),

            # 2. Pointwise Convolution (channel mixing SECOND)
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            norm_layer_out,
            nn.PReLU(out_channels)
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor (B, in_channels, D, H, W)

        Returns:
            Upsampled tensor (B, out_channels, D', H', W')
        """
        return self.depth_wise_separable_conv_transpose(x)

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for depthwise separable transposed convolution.

        Args:
            input_shape: Input tensor shape (B, C, D, H, W)

        Returns:
            Total FLOPs for this layer
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # Calculate output spatial dimensions
        d_out = (d_in - 1) * self.stride[0] - 2 * self.padding[0] + self.kernel_size[0] + self.output_padding[0]
        h_out = (h_in - 1) * self.stride[1] - 2 * self.padding[1] + self.kernel_size[1] + self.output_padding[1]
        w_out = (w_in - 1) * self.stride[2] - 2 * self.padding[2] + self.kernel_size[2] + self.output_padding[2]

        # 1. Depthwise transposed convolution FLOPs
        depthwise_transpose_flops = (
            self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] *
            self.in_channels *
            d_out * h_out * w_out
        )

        # 2. Pointwise convolution FLOPs (1×1×1 conv on upsampled dimensions)
        pointwise_flops = (
            self.in_channels * self.out_channels *
            d_out * h_out * w_out
        )

        total_flops = depthwise_transpose_flops + pointwise_flops

        return total_flops
