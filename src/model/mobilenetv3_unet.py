"""
MobileNetV3-UNet: Efficient 3D U-Net for Medical Image Segmentation.

Combines MobileNetV3's efficiency with U-Net's skip connections for
high-performance medical image segmentation with low computational cost.

Architecture:
- Encoder: MobileNetV3-style inverted residuals with SE blocks
- Decoder: Lightweight upsampling + fusion
- Skip connections: U-Net style
- Activations: h-swish (efficient approximation of swish)

Reference:
- MobileNetV3: https://arxiv.org/abs/1905.02244
- U-Net: https://arxiv.org/abs/1505.04597
"""

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.network_building_block.mobilenetv3_blocks import (
    HardSwish,
    InvertedResidual3D,
    MobileNetV3Stage3D
)

MRI_VOLUME_METADATA: dict[str, Any] = {
    "origin": (-223.50292558502, 223.5, -123.99472688356),
    "spacing": (2.0000000005566174, 1.0, 1.0),
    "direction": (
        0.9999999997216766,
        0.0,
        0.0,
        -1.0,
        0.0,
        -2.359336211343342e-05,
        0.0,
        0.9999999997216766,
    ),
    "volume_shape": (125, 448, 448),
    "label_values": (0, 1),
}


class LightweightDecoder3D(nn.Module):
    """
    Lightweight decoder block for MobileNetV3-UNet.

    Architecture:
        Upsample → Concat with skip → 1×1×1 conv (channel fusion) → InvertedResidual

    Args:
        in_channels (int): Input channels from previous decoder stage
        skip_channels (int): Channels from encoder skip connection
        out_channels (int): Output channels
        upsample_stride (int): Upsampling factor (default: 2)
        expansion_ratio (int): MBConv expansion ratio (default: 4)
        use_se (bool): Use Squeeze-and-Excitation (default: True)
    """
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        upsample_stride=2,
        expansion_ratio=4,
        use_se=True
    ):
        super().__init__()

        # Upsampling: ConvTranspose3d
        self.upsample = nn.ConvTranspose3d(
            in_channels,
            in_channels,
            kernel_size=upsample_stride,
            stride=upsample_stride,
            bias=False
        )
        self.upsample_bn = nn.BatchNorm3d(in_channels)
        self.upsample_act = HardSwish()

        # Channel fusion after concatenation (in_channels + skip_channels → out_channels)
        concat_channels = in_channels + skip_channels
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(concat_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            HardSwish()
        )

        # Feature refinement with InvertedResidual
        self.refine = InvertedResidual3D(
            in_channels=out_channels,
            out_channels=out_channels,
            stride=1,
            expansion_ratio=expansion_ratio,
            use_se=use_se,
            activation='hswish'
        )

    def forward(self, x, skip):
        """
        Args:
            x: Input from previous decoder stage (B, in_ch, D, H, W)
            skip: Skip connection from encoder (B, skip_ch, D', H', W')

        Returns:
            Output tensor (B, out_ch, D', H', W')
        """
        # Upsample
        x = self.upsample(x)
        x = self.upsample_bn(x)
        x = self.upsample_act(x)

        # Handle spatial mismatch (if any)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)

        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)

        # Channel fusion
        x = self.fusion_conv(x)

        # Feature refinement
        x = self.refine(x)

        return x


class MobileNetV3UNet(nn.Module):
    """
    MobileNetV3-UNet for 3D Medical Image Segmentation.

    Efficient U-Net using MobileNetV3 building blocks:
    - Inverted residuals with linear bottleneck
    - Squeeze-and-Excitation attention
    - h-swish activations
    - Lightweight decoder

    Args:
        in_channels (int): Number of input channels (default: 1 for MRI/CT)
        num_classes (int): Number of output segmentation classes
        encoder_channels (Sequence[int]): Channel progression for encoder stages
                                         (default: [16, 24, 40, 80, 112, 160])
        decoder_channels (Sequence[int]): Channel progression for decoder stages
                                         (default: [112, 80, 40, 24, 16])
        num_blocks_per_stage (Sequence[int]): Number of InvertedResidual blocks per stage
                                              (default: [1, 2, 3, 3, 2, 2])
        expansion_ratios (Sequence[int]): Expansion ratios for each stage
                                         (default: [1, 4, 4, 4, 6, 6])
        use_se (Sequence[bool]): Whether to use SE in each stage
                                (default: all True)
        stem_channels (int): Initial stem convolution output channels (default: 16)
        metadata (dict): MRI volume metadata for reference

    Input shape: (B, in_channels, D, H, W)
    Output shape: (B, num_classes, D, H, W)
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        encoder_channels: Sequence[int] = (16, 24, 40, 80, 112, 160),
        decoder_channels: Sequence[int] = (112, 80, 40, 24, 16),
        num_blocks_per_stage: Sequence[int] = (1, 2, 3, 3, 2, 2),
        expansion_ratios: Sequence[int] = (1, 4, 4, 4, 6, 6),
        use_se: Sequence[bool] | None = None,
        stem_channels: int = 16,
        *,
        metadata: dict[str, Any] = MRI_VOLUME_METADATA,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.decoder_channels = list(decoder_channels)
        self.stem_channels = stem_channels
        self.metadata = dict(metadata)
        self.num_encoder_stages = len(encoder_channels)

        # Default: use SE in all stages
        if use_se is None:
            use_se = [True] * self.num_encoder_stages

        # ----------------- STEM -----------------
        # Initial convolution: (B, 1, D, H, W) → (B, stem_channels, D, H, W)
        self.stem = nn.Sequential(
            nn.Conv3d(
                in_channels, stem_channels,
                kernel_size=3, stride=1, padding=1,
                bias=False
            ),
            nn.BatchNorm3d(stem_channels),
            HardSwish()
        )

        # ----------------- ENCODER -----------------
        self.encoder_stages = nn.ModuleList()

        for idx in range(self.num_encoder_stages):
            in_ch = stem_channels if idx == 0 else encoder_channels[idx - 1]
            out_ch = encoder_channels[idx]
            num_blocks = num_blocks_per_stage[idx]
            expansion = expansion_ratios[idx]
            use_se_stage = use_se[idx]

            # First stage: stride=1 (no downsampling)
            # Subsequent stages: stride=2 (downsampling)
            stride = 1 if idx == 0 else 2

            self.encoder_stages.append(
                MobileNetV3Stage3D(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    num_blocks=num_blocks,
                    stride=stride,
                    expansion_ratio=expansion,
                    use_se=use_se_stage,
                    activation='hswish'
                )
            )

        # ----------------- BOTTLENECK -----------------
        # Additional processing at bottleneck (optional)
        bottleneck_ch = encoder_channels[-1]
        self.bottleneck = InvertedResidual3D(
            in_channels=bottleneck_ch,
            out_channels=bottleneck_ch,
            stride=1,
            expansion_ratio=6,
            use_se=True,
            activation='hswish'
        )

        # ----------------- DECODER -----------------
        self.decoder_stages = nn.ModuleList()

        # Decoder processes from deep to shallow
        # decoder_channels = [112, 80, 40, 24, 16] for encoder_channels = [16, 24, 40, 80, 112, 160]
        # Skip connections from encoder stages (in reverse order): [112, 80, 40, 24, 16]

        for idx in range(len(decoder_channels)):
            # Input from previous decoder stage (or bottleneck)
            in_ch = encoder_channels[-1] if idx == 0 else decoder_channels[idx - 1]

            # Skip connection from encoder (reverse order)
            # For idx=0: encoder_channels[-2] (e.g., 112)
            # For idx=1: encoder_channels[-3] (e.g., 80)
            skip_ch = encoder_channels[-(idx + 2)]

            # Output channels for this decoder stage
            out_ch = decoder_channels[idx]

            self.decoder_stages.append(
                LightweightDecoder3D(
                    in_channels=in_ch,
                    skip_channels=skip_ch,
                    out_channels=out_ch,
                    upsample_stride=2,
                    expansion_ratio=4,
                    use_se=True
                )
            )

        # ----------------- HEAD -----------------
        # Final segmentation head
        final_ch = decoder_channels[-1]
        self.head = nn.Sequential(
            nn.Conv3d(final_ch, final_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(final_ch),
            HardSwish(),
            nn.Conv3d(final_ch, num_classes, kernel_size=1, bias=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MobileNetV3-UNet.

        Args:
            x: Input tensor (B, in_channels, D, H, W)

        Returns:
            Logits (B, num_classes, D, H, W)
        """
        input_spatial = x.shape[2:]

        # Stem
        x = self.stem(x)

        # Encoder with skip connections
        skips = []
        for encoder in self.encoder_stages:
            x = encoder(x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder (use skips in reverse order, excluding the last one)
        # skips = [stage0, stage1, stage2, stage3, stage4, stage5]
        # We use: [stage4, stage3, stage2, stage1, stage0] for decoder
        decoder_skips = list(reversed(skips[:-1]))

        for decoder, skip in zip(self.decoder_stages, decoder_skips):
            x = decoder(x, skip)

        # Final spatial restoration (if needed)
        if x.shape[2:] != input_spatial:
            x = F.interpolate(x, size=input_spatial, mode='trilinear', align_corners=False)

        # Segmentation head
        logits = self.head(x)

        return logits

    def summary(self, verbose: bool = True) -> dict[str, Any]:
        """Print model summary."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        if verbose:
            print("=" * 100)
            print(f"{'MobileNetV3-UNet (3D Medical Image Segmentation)':^100}")
            print("=" * 100)
            print(f"\nArchitecture: MobileNetV3 inverted residuals + U-Net skip connections")
            print(f"Encoder stages: {self.num_encoder_stages}")
            print(f"Encoder channels: {self.encoder_channels}")
            print(f"Decoder channels: {self.decoder_channels}")
            print(f"Features: h-swish, SE attention, linear bottleneck")
            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print("=" * 100)

        return {"total_params": total_params, "trainable_params": trainable_params}


# Predefined configurations
def mobilenetv3_unet_small(num_classes=2):
    """
    MobileNetV3-UNet Small variant.

    Optimized for speed with fewer parameters.
    Suitable for: Real-time inference, edge devices, quick prototyping
    """
    return MobileNetV3UNet(
        in_channels=1,
        num_classes=num_classes,
        encoder_channels=(16, 24, 32, 48, 64, 80),
        decoder_channels=(64, 48, 32, 24, 16),
        num_blocks_per_stage=(1, 1, 2, 2, 1, 1),
        expansion_ratios=(1, 3, 3, 4, 4, 4),
        stem_channels=16
    )


def mobilenetv3_unet_large(num_classes=2):
    """
    MobileNetV3-UNet Large variant.

    Optimized for accuracy with more parameters.
    Suitable for: High-accuracy requirements, sufficient compute resources
    """
    return MobileNetV3UNet(
        in_channels=1,
        num_classes=num_classes,
        encoder_channels=(16, 24, 40, 80, 112, 160),
        decoder_channels=(112, 80, 40, 24, 16),
        num_blocks_per_stage=(1, 2, 3, 3, 2, 2),
        expansion_ratios=(1, 4, 4, 4, 6, 6),
        stem_channels=16
    )


def mobilenetv3_unet_xlarge(num_classes=2):
    """
    MobileNetV3-UNet XLarge variant.

    Maximum capacity for best accuracy.
    Suitable for: Research, maximum performance requirements
    """
    return MobileNetV3UNet(
        in_channels=1,
        num_classes=num_classes,
        encoder_channels=(24, 32, 48, 96, 136, 192, 256),
        decoder_channels=(192, 136, 96, 48, 32, 24),
        num_blocks_per_stage=(1, 2, 3, 4, 3, 2, 2),
        expansion_ratios=(1, 4, 4, 4, 6, 6, 6),
        stem_channels=24
    )


if __name__ == "__main__":
    print("Testing MobileNetV3-UNet variants\n")
    print("=" * 80)

    # Test Small variant
    print("\n--- MobileNetV3-UNet Small ---")
    model_small = mobilenetv3_unet_small(num_classes=2)
    x = torch.randn(1, 1, 64, 128, 128)
    out = model_small(x)
    print(f"Input: {x.shape}")
    print(f"Output: {out.shape}")
    model_small.summary()

    # Test Large variant
    print("\n--- MobileNetV3-UNet Large ---")
    model_large = mobilenetv3_unet_large(num_classes=2)
    out = model_large(x)
    print(f"Input: {x.shape}")
    print(f"Output: {out.shape}")
    model_large.summary()

    # Test XLarge variant
    print("\n--- MobileNetV3-UNet XLarge ---")
    model_xlarge = mobilenetv3_unet_xlarge(num_classes=2)
    out = model_xlarge(x)
    print(f"Input: {x.shape}")
    print(f"Output: {out.shape}")
    model_xlarge.summary()

    print("\n" + "=" * 80)
    print("✅ All MobileNetV3-UNet variants created successfully!")
