"""
MobileNetV3 Building Blocks for 3D Medical Image Segmentation.

Implements key components from MobileNetV3:
- h-swish and h-sigmoid activations (more efficient than standard swish)
- Inverted Residual blocks with Squeeze-and-Excitation
- Linear bottleneck (no activation after final projection)

Reference: "Searching for MobileNetV3" (Howard et al., 2019)
https://arxiv.org/abs/1905.02244
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HardSwish(nn.Module):
    """
    Hard Swish activation (h-swish).

    Approximates Swish/SiLU with ReLU6 for efficiency:
        h-swish(x) = x * ReLU6(x + 3) / 6

    Benefits:
    - Faster than standard swish (no exponential)
    - Hardware-friendly (uses ReLU6)
    - Similar performance to swish in practice

    Input/Output shape: Any
    """
    def forward(self, x):
        return x * F.relu6(x + 3.0) / 6.0


class HardSigmoid(nn.Module):
    """
    Hard Sigmoid activation (h-sigmoid).

    Approximates Sigmoid with ReLU6 for efficiency:
        h-sigmoid(x) = ReLU6(x + 3) / 6

    Used in SE blocks for gating.

    Input/Output shape: Any
    """
    def forward(self, x):
        return F.relu6(x + 3.0) / 6.0


class SqueezeExcite3D(nn.Module):
    """
    Squeeze-and-Excitation block for 3D with h-sigmoid activation.

    MobileNetV3 style: Uses h-sigmoid instead of standard sigmoid.

    Architecture:
        Input → GlobalAvgPool → FC(reduce) → ReLU → FC(expand) → h-sigmoid → Scale input

    Args:
        in_channels (int): Number of input channels
        reduction_ratio (int): Channel reduction ratio (default: 4)

    Input shape: (B, C, D, H, W)
    Output shape: (B, C, D, H, W)
    """
    def __init__(self, in_channels, reduction_ratio=4):
        super().__init__()

        reduced_channels = max(1, in_channels // reduction_ratio)

        self.squeeze = nn.AdaptiveAvgPool3d(1)
        self.excite = nn.Sequential(
            nn.Conv3d(in_channels, reduced_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(reduced_channels, in_channels, kernel_size=1, bias=True),
            HardSigmoid()  # MobileNetV3 uses h-sigmoid instead of sigmoid
        )

    def forward(self, x):
        # Squeeze: (B, C, D, H, W) → (B, C, 1, 1, 1)
        scale = self.squeeze(x)
        # Excite: (B, C, 1, 1, 1) → (B, C, 1, 1, 1)
        scale = self.excite(scale)
        # Scale input
        return x * scale


class InvertedResidual3D(nn.Module):
    """
    MobileNetV3 Inverted Residual Block for 3D.

    Architecture (MBConv):
        Input → Expand (1×1×1) → Depthwise (3×3×3) → SE → Project (1×1×1) → Output
                     ↓              ↓                        ↓
                  h-swish       h-swish              Linear (no activation)

    Key features:
    - Inverted design: narrow → wide → narrow
    - Depthwise separable convolutions
    - Optional Squeeze-and-Excitation
    - Linear bottleneck (no activation after final projection)
    - Skip connection when stride=1 and in_ch == out_ch

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Depthwise conv kernel size (default: 3)
        stride (int): Stride for depthwise conv (default: 1)
        expansion_ratio (int): Channel expansion ratio (default: 4)
                              - MobileNetV3-Large uses 3, 4, 6
                              - MobileNetV3-Small uses 3, 4
        use_se (bool): Whether to use Squeeze-and-Excitation (default: True)
        se_reduction (int): SE channel reduction ratio (default: 4)
        activation (str): Activation type - 'hswish' or 'relu' (default: 'hswish')

    Input shape: (B, in_channels, D, H, W)
    Output shape:
        - If stride=1: (B, out_channels, D, H, W)
        - If stride=2: (B, out_channels, D//2, H//2, W//2)
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        expansion_ratio=4,
        use_se=True,
        se_reduction=4,
        activation='hswish'
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.use_residual = (stride == 1 and in_channels == out_channels)

        # Activation function
        if activation == 'hswish':
            self.act = HardSwish()
        elif activation == 'relu':
            self.act = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Calculate expanded channels
        expanded_channels = in_channels * expansion_ratio
        padding = kernel_size // 2

        layers = []

        # 1. Expansion phase (1×1×1 conv) - only if expansion_ratio > 1
        if expansion_ratio > 1:
            layers.extend([
                nn.Conv3d(in_channels, expanded_channels, kernel_size=1, bias=False),
                nn.BatchNorm3d(expanded_channels),
                self.act
            ])

        # 2. Depthwise convolution (3×3×3 or 5×5×5)
        layers.extend([
            nn.Conv3d(
                expanded_channels if expansion_ratio > 1 else in_channels,
                expanded_channels if expansion_ratio > 1 else in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=expanded_channels if expansion_ratio > 1 else in_channels,
                bias=False
            ),
            nn.BatchNorm3d(expanded_channels if expansion_ratio > 1 else in_channels),
            self.act
        ])

        self.conv = nn.Sequential(*layers)

        # 3. Squeeze-and-Excitation (optional)
        self.use_se = use_se
        if use_se:
            self.se = SqueezeExcite3D(
                expanded_channels if expansion_ratio > 1 else in_channels,
                reduction_ratio=se_reduction
            )

        # 4. Projection phase (1×1×1 conv with linear bottleneck)
        self.project = nn.Sequential(
            nn.Conv3d(
                expanded_channels if expansion_ratio > 1 else in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm3d(out_channels)
            # NO activation here (linear bottleneck)
        )

    def forward(self, x):
        identity = x

        # Expansion + Depthwise
        x = self.conv(x)

        # Squeeze-and-Excitation
        if self.use_se:
            x = self.se(x)

        # Projection (linear bottleneck)
        x = self.project(x)

        # Residual connection
        if self.use_residual:
            x = x + identity

        return x


class MobileNetV3Stage3D(nn.Module):
    """
    MobileNetV3 Stage: Multiple InvertedResidual blocks.

    A stage consists of:
    - First block with stride (downsampling)
    - Remaining blocks with stride=1 (feature refinement)

    Args:
        in_channels (int): Input channels
        out_channels (int): Output channels
        num_blocks (int): Number of inverted residual blocks
        stride (int): Stride for first block (default: 2 for downsampling)
        expansion_ratio (int): Channel expansion ratio (default: 4)
        use_se (bool): Use Squeeze-and-Excitation (default: True)
        activation (str): Activation type (default: 'hswish')

    Input shape: (B, in_channels, D, H, W)
    Output shape:
        - If stride=1: (B, out_channels, D, H, W)
        - If stride=2: (B, out_channels, D//2, H//2, W//2)
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks,
        stride=2,
        expansion_ratio=4,
        use_se=True,
        activation='hswish'
    ):
        super().__init__()

        blocks = []

        # First block with stride (downsampling or same resolution)
        blocks.append(
            InvertedResidual3D(
                in_channels=in_channels,
                out_channels=out_channels,
                stride=stride,
                expansion_ratio=expansion_ratio,
                use_se=use_se,
                activation=activation
            )
        )

        # Remaining blocks (stride=1, feature refinement)
        for _ in range(num_blocks - 1):
            blocks.append(
                InvertedResidual3D(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    stride=1,
                    expansion_ratio=expansion_ratio,
                    use_se=use_se,
                    activation=activation
                )
            )

        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)
