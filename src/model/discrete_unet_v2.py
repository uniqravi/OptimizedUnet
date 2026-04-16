"""
Phase 2 Discrete U-Net V2: Configurable architecture for comparison.

This module provides flexible U-Net with dynamic depth based on genotype:
1. SE-UNet: All Squeeze-Excitation blocks
2. GELAN-UNet: All GELAN blocks
3. ChannelDepth-UNet: All ChannelDepthWise attention blocks
4. NAS-Discovered-UNet: Mixed architecture from NAS V2 search (epoch 80)

All variants use:
- Fixed DepthwiseSeparableTransposeConv3d for upsampling
- Configurable encoder channels (dynamic depth)
- Symmetric decoder
"""
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.unet_architecture.channel_depth_encoder_stage import ChannelDepthEncoderStage
from model.unet_architecture.gelan_encoder_stage import GLENEncoderStage
from model.unet_architecture.se_encoder_stage import SeEncoderStage
from model.network_building_block.dw_sep_conv_transpose import DepthWiseSeparableConvTranspose3DV2
from model.network_building_block.skip_fusion import build_skip_fusion_modules
from model.nas.nas_helper import _int_scale_or_tuple_3t, stride_to_int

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

# Genotype type
OperationType = Literal["se", "gelan", "depth_channel_se"]


class Genotype:
    """
    Architecture genotype defining operations at each stage.

    The number of encoder stages is determined by len(encoder_ops).
    Decoder will have the same number of stages symmetrically.

    Attributes:
        name: Architecture name
        encoder_ops: List of operations for encoder stages (length determines depth)
        bottleneck_op: Operation for bottleneck
        decoder_fusion_ops: List of operations for decoder fusion (must match encoder length)
    """
    def __init__(
        self,
        name: str,
        encoder_ops: list[OperationType],
        bottleneck_op: OperationType,
        decoder_fusion_ops: list[OperationType],
    ):
        if len(encoder_ops) != len(decoder_fusion_ops):
            raise ValueError(
                f"Encoder and decoder fusion must have same length. "
                f"Got encoder={len(encoder_ops)}, decoder={len(decoder_fusion_ops)}"
            )
        if len(encoder_ops) < 1:
            raise ValueError("At least 1 encoder stage required")

        self.name = name
        self.encoder_ops = encoder_ops
        self.bottleneck_op = bottleneck_op
        self.decoder_fusion_ops = decoder_fusion_ops
        self.num_stages = len(encoder_ops)

    def __repr__(self):
        return (
            f"Genotype(name='{self.name}', "
            f"stages={self.num_stages}, "
            f"encoder={self.encoder_ops}, "
            f"bottleneck={self.bottleneck_op}, "
            f"decoder_fusion={self.decoder_fusion_ops})"
        )


# Predefined genotypes (3 encoder stages + 1 bottleneck)
GENOTYPE_ALL_SE = Genotype(
    name="SE_UNet",
    encoder_ops=["se", "se", "se"],
    bottleneck_op="se",
    decoder_fusion_ops=["se", "se", "se"],
)

GENOTYPE_ALL_GELAN = Genotype(
    name="GELAN_UNet",
    encoder_ops=["gelan", "gelan", "gelan"],
    bottleneck_op="gelan",
    decoder_fusion_ops=["gelan", "gelan", "gelan"],
)

GENOTYPE_ALL_DEPTH_CHANNEL = Genotype(
    name="ChannelDepth_UNet",
    encoder_ops=["depth_channel_se", "depth_channel_se", "depth_channel_se"],
    bottleneck_op="depth_channel_se",
    decoder_fusion_ops=["depth_channel_se", "depth_channel_se", "depth_channel_se"],
)

GENOTYPE_NAS_DISCOVERED = Genotype(
    name="NAS_Discovered_UNet",
    # Based on NAS V2 epoch 80 alphas
    encoder_ops=["gelan", "se", "gelan"],  # [65.5%, 39.8%, 38.6%]
    bottleneck_op="depth_channel_se",  # 55.4%
    decoder_fusion_ops=["gelan", "se", "se"],  # [41.6%, 42.8%, 53.8%]
)


def _create_operation(
    op_type: OperationType,
    in_channels: int,
    out_channels: int,
    stride: int,
) -> nn.Module:
    """Factory function to create operation blocks."""
    if op_type == "se":
        return SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=stride,
            reduction_ratio=8,
        )
    elif op_type == "gelan":
        return GLENEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=stride,
            split_ratio=0.5,
        )
    elif op_type == "depth_channel_se":
        return ChannelDepthEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=stride,
            reduction_ratio=8,
            depth_kernel=3,
        )
    else:
        raise ValueError(f"Unknown operation type: {op_type}")


class DiscreteUNetV2(nn.Module):
    """
    Configurable Discrete U-Net V2 with dynamic depth.

    Builds U-Net with specific operations at each stage based on genotype.
    Number of stages determined by genotype.encoder_ops length.
    No MixedOps - designed for Phase 2 training from scratch.
    """
    def __init__(
        self,
        genotype: Genotype,
        in_channels: int = 1,
        num_classes: int = 2,
        stem_kernel_size: _int_scale_or_tuple_3t | None = (1, 3, 3),
        stem_stride: _int_scale_or_tuple_3t = 1,
        stem_padding: _int_scale_or_tuple_3t = (0, 1, 1),
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        down_strides: Sequence[_int_scale_or_tuple_3t] | None = None,
        norm_type: str = "batch",  # "batch" or "instance"
        skip_mode: str = "fusion",
        *,
        metadata: dict[str, Any] = MRI_VOLUME_METADATA,
    ) -> None:
        """
        Args:
            genotype: Architecture specification (use predefined or custom)
            encoder_channels: Channel progression (length must be genotype.num_stages + 1)
                              Last channel is for bottleneck
            norm_type: Normalization type for upsampling blocks
                - "batch": BatchNorm3d (requires batch_size > 1, better for Phase 2)
                - "instance": InstanceNorm3d (works with batch_size=1, used in NAS)
            skip_mode: Skip connection fusion mode ('fusion', 'concat', 'bifpn', 'spatial_gate', 'add')
        """
        super().__init__()

        # Validate encoder_channels matches genotype
        expected_channels = genotype.num_stages + 1  # stages + bottleneck
        if len(encoder_channels) != expected_channels:
            raise ValueError(
                f"Genotype '{genotype.name}' has {genotype.num_stages} encoder stages, "
                f"requiring {expected_channels} channel values (stages + bottleneck). "
                f"Got {len(encoder_channels)}. "
                f"Expected: encoder_channels=({', '.join(str(c) for c in encoder_channels[:expected_channels])}...)"
            )

        self.genotype = genotype
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.stem_channels = self.encoder_channels[0]
        self.metadata = dict(metadata)
        self.norm_type = norm_type
        self.skip_mode = skip_mode
        self.num_stages = genotype.num_stages

        # Tuple helpers
        def _to3(v, default=(1, 1, 1)):
            if isinstance(v, tuple):
                return tuple(int(x) for x in v)
            return (int(v), int(v), int(v)) if isinstance(v, (int,)) else default

        # Normalize stem params
        self.stem_kernel_size = None if stem_kernel_size is None else (
            stem_kernel_size if isinstance(stem_kernel_size, tuple) else (stem_kernel_size,) * 3
        )
        self.stem_stride = _to3(stem_stride, (1, 1, 1))
        self.stem_padding = stem_padding if isinstance(stem_padding, tuple) else (stem_padding,) * 3

        # Encoder/bottleneck stride schedule
        num_strides_needed = self.num_stages + 1  # encoder stages + bottleneck
        default_stride = (2,) * num_strides_needed
        self.down_strides = list(down_strides or default_stride)
        if len(self.down_strides) != num_strides_needed:
            raise ValueError(
                f"Expected {num_strides_needed} down strides for {self.num_stages} stages, "
                f"received {len(self.down_strides)}."
            )

        # Select normalization layer
        if norm_type == "batch":
            norm_layer = nn.BatchNorm3d
        else:
            norm_layer = lambda channels: nn.InstanceNorm3d(channels, affine=True)

        # ----------------- STEM -----------------
        if self.stem_kernel_size is not None:
            second_kernel = (1, 1, 1)
            self.stem = nn.Sequential(
                nn.Conv3d(
                    in_channels, self.stem_channels,
                    kernel_size=self.stem_kernel_size, stride=1,
                    padding=tuple(k // 2 for k in self.stem_kernel_size),
                    bias=False
                ),
                norm_layer(self.stem_channels),
                nn.PReLU(self.stem_channels),
                nn.Conv3d(
                    self.stem_channels, self.stem_channels,
                    kernel_size=second_kernel, stride=self.stem_stride,
                    padding=tuple(k // 2 for k in second_kernel),
                    bias=False
                ),
                norm_layer(self.stem_channels),
                nn.PReLU(self.stem_channels),
            )
            if any(s > 1 for s in self.stem_stride):
                self.down_strides[0] = 1

            self.decoder_stem = (
                nn.Sequential(
                    nn.ConvTranspose3d(
                        self.encoder_channels[0], self.encoder_channels[0],
                        kernel_size=self.stem_stride, stride=self.stem_stride,
                        bias=False
                    ),
                    nn.Conv3d(
                        self.encoder_channels[0], self.encoder_channels[0],
                        kernel_size=self.stem_kernel_size,
                        padding=tuple(k // 2 for k in self.stem_kernel_size),
                        bias=True
                    ),
                    nn.PReLU(self.encoder_channels[0]),
                )
                if any(s > 1 for s in self.stem_stride)
                else nn.Identity()
            )
        else:
            fallback_kernel = (3, 3, 3)
            fallback_pad = (1, 1, 1)
            self.stem = nn.Sequential(
                nn.Conv3d(
                    in_channels, self.stem_channels,
                    kernel_size=fallback_kernel, stride=(1, 1, 1),
                    padding=fallback_pad,
                    bias=False
                ),
                norm_layer(self.stem_channels),
                nn.PReLU(self.stem_channels),
            )
            self.decoder_stem = nn.Identity()

        # ----------------- BUILD ENCODER FROM GENOTYPE (DYNAMIC) -----------------
        self.encoder_stages = nn.ModuleList()
        for idx in range(self.num_stages):
            in_ch = self.stem_channels if idx == 0 else self.encoder_channels[idx - 1]
            out_ch = self.encoder_channels[idx]
            stride = stride_to_int(self.down_strides[idx])

            stage = _create_operation(
                genotype.encoder_ops[idx],
                in_channels=in_ch,
                out_channels=out_ch,
                stride=stride,
            )
            self.encoder_stages.append(stage)

        # ----------------- BOTTLENECK -----------------
        self.bottleneck = _create_operation(
            genotype.bottleneck_op,
            in_channels=self.encoder_channels[self.num_stages - 1],
            out_channels=self.encoder_channels[self.num_stages],
            stride=stride_to_int(self.down_strides[self.num_stages]),
        )

        # ----------------- SKIP FUSION -----------------
        self.skip_fusion_modules = build_skip_fusion_modules(
            skip_mode=skip_mode,
            encoder_channels=self.encoder_channels[:self.num_stages],
            num_stages=self.num_stages,
        )

        # ----------------- DECODER (Fixed Upsampling + Genotype Fusion) -----------------
        self.upsample_stages = nn.ModuleList()
        self.fusion_stages = nn.ModuleList()

        for idx in range(self.num_stages):
            # Decoder mirrors encoder in reverse
            enc_idx = self.num_stages - idx - 1
            up_in = self.encoder_channels[enc_idx + 1]
            up_out = self.encoder_channels[enc_idx]
            upsample_stride = stride_to_int(self.down_strides[enc_idx + 1])

            # Fixed upsampling
            upsample = DepthWiseSeparableConvTranspose3DV2(
                in_channels=up_in,
                out_channels=up_out,
                kernel_size=2,
                stride=upsample_stride,
                norm_type=norm_type,
            )
            self.upsample_stages.append(upsample)

            # Fusion block from genotype
            fusion_in_ch = up_out * 2 if skip_mode == 'concat' else up_out
            fusion = _create_operation(
                genotype.decoder_fusion_ops[idx],
                in_channels=fusion_in_ch,
                out_channels=up_out,
                stride=1,
            )
            self.fusion_stages.append(fusion)

        # ----------------- HEAD -----------------
        self.head = nn.Conv3d(self.encoder_channels[0], num_classes, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_spatial = x.shape[2:]

        # 1) Stem
        x = self.stem(x)

        # 2) Encoder path with skip connections
        skips = []
        for encoder in self.encoder_stages:
            x = encoder(x)
            skips.append(x)

        # 3) Bottleneck
        x = self.bottleneck(x)

        # 4) Decoder: upsample → align → skip fusion → fusion
        for idx, (upsample, fusion, skip) in enumerate(zip(self.upsample_stages, self.fusion_stages, reversed(skips))):
            x = upsample(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            if self.skip_mode == 'concat':
                x = torch.cat([x, skip], dim=1)
            else:
                x = self.skip_fusion_modules[idx](x, skip)
            x = fusion(x)

        # 5) Tail balancing
        x = self.decoder_stem(x)

        # 6) Final spatial restore
        if x.shape[2:] != input_spatial:
            x = F.interpolate(x, size=input_spatial, mode='trilinear', align_corners=False)

        # 7) Logits
        return self.head(x)

    def summary(self, input_shape: tuple[int, int, int, int, int] = (1, 1, 125, 448, 448), verbose: bool = True) -> dict[str, Any]:
        """Print model summary."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        if verbose:
            print("=" * 100)
            print(f"{f'DiscreteUNetV2: {self.genotype.name}':^100}")
            print("=" * 100)
            print(f"\nArchitecture Configuration ({self.num_stages} encoder stages):")
            print(f"  Encoder:")
            for idx, op in enumerate(self.genotype.encoder_ops):
                print(f"    Stage {idx}: {op} (channels: {self.encoder_channels[idx]})")
            print(f"  Bottleneck: {self.genotype.bottleneck_op} (channels: {self.encoder_channels[self.num_stages]})")
            print(f"  Decoder Upsampling: DepthWiseSeparableConvTranspose3DV2 (norm: {self.norm_type})")
            print(f"  Decoder Fusion:")
            for idx, op in enumerate(self.genotype.decoder_fusion_ops):
                dec_ch = self.encoder_channels[self.num_stages - idx - 1]
                print(f"    Stage {idx}: {op} (channels: {dec_ch})")

            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print(f"Non-trainable params: {total_params - trainable_params:,}")
            print("=" * 100)

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "genotype": self.genotype.name,
            "num_stages": self.num_stages,
        }


# Convenience factory functions
def create_se_unet(**kwargs) -> DiscreteUNetV2:
    """Create U-Net with all SE blocks."""
    return DiscreteUNetV2(genotype=GENOTYPE_ALL_SE, **kwargs)


def create_gelan_unet(**kwargs) -> DiscreteUNetV2:
    """Create U-Net with all GELAN blocks."""
    return DiscreteUNetV2(genotype=GENOTYPE_ALL_GELAN, **kwargs)


def create_depth_channel_unet(**kwargs) -> DiscreteUNetV2:
    """Create U-Net with all ChannelDepthWise blocks."""
    return DiscreteUNetV2(genotype=GENOTYPE_ALL_DEPTH_CHANNEL, **kwargs)


def create_nas_discovered_unet(**kwargs) -> DiscreteUNetV2:
    """Create U-Net with NAS discovered architecture (epoch 80)."""
    return DiscreteUNetV2(genotype=GENOTYPE_NAS_DISCOVERED, **kwargs)
