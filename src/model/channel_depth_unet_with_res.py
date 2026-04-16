"""
ChannelDepth-UNet with Residual Blocks: U-Net with ChannelDepth Attention and Configurable Depth via Residual Blocks.

Improvements over V1:
- Adds configurable number of DepthwiseResBlock3D per stage (num_res_blocks parameter)
- Increased depth: 3-6 conv layers per stage (vs 1 in v1)
- Better gradient flow through residual connections
- Same ChannelDepth attention mechanism as v1

This addresses the main limitation of v1 (insufficient depth, only 1 conv layer per stage)
which resulted in small receptive fields and poor performance (24-26% Dice).
"""
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.unet_architecture.channel_depth_encoder_stage_v2 import ChannelDepthEncoderStageWithRes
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


class ChannelDepthUNetWithRes(nn.Module):
    """
    ChannelDepth-UNet with Residual Blocks with configurable depth via residual blocks.

    Uses ChannelDepth attention (combined channel and depth attention) at all stages
    with added depth through configurable number of residual blocks per stage.

    Args:
        in_channels: Number of input channels (default: 1 for CT/MRI)
        num_classes: Number of output segmentation classes
        stem_kernel_size: Stem convolution kernel size
        stem_stride: Stem convolution stride
        encoder_channels: Channel dimensions for encoder stages (default: [64, 128, 256, 512])
        down_strides: Downsampling strides for each stage
        reduction_ratio: Channel reduction ratio for attention (default: 16)
        depth_kernel: Kernel size for depth-wise mixing (default: 3)
        norm_type: Normalization type ("batch" or "instance")
        num_res_blocks: Number of residual blocks per stage (default: 2)
                       - 1 block = +2 conv layers/stage (total 3-4 layers)
                       - 2 blocks = +4 conv layers/stage (total 5-6 layers)
        metadata: MRI volume metadata for reference
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        stem_kernel_size: _int_scale_or_tuple_3t | None = (1, 3, 3),
        stem_stride: _int_scale_or_tuple_3t = 1,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        down_strides: Sequence[_int_scale_or_tuple_3t] | None = None,
        reduction_ratio: int = 16,
        depth_kernel: int = 3,
        norm_type: str = "batch",
        num_res_blocks: int = 2,
        skip_mode: str = "fusion",
        *,
        metadata: dict[str, Any] = MRI_VOLUME_METADATA,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.stem_channels = self.encoder_channels[0]
        self.metadata = dict(metadata)
        self.norm_type = norm_type
        self.reduction_ratio = reduction_ratio
        self.depth_kernel = depth_kernel
        self.num_res_blocks = num_res_blocks
        self.skip_mode = skip_mode
        self.num_stages = len(encoder_channels) - 1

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

        # Stride schedule
        num_strides_needed = self.num_stages + 1
        default_stride = (2,) * num_strides_needed
        self.down_strides = list(down_strides or default_stride)

        # Select normalization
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
            self.stem = nn.Sequential(
                nn.Conv3d(in_channels, self.stem_channels, kernel_size=(3, 3, 3),
                         stride=(1, 1, 1), padding=(1, 1, 1), bias=False),
                norm_layer(self.stem_channels),
                nn.PReLU(self.stem_channels),
            )
            self.decoder_stem = nn.Identity()

        # ----------------- ENCODER (ChannelDepth V2 with residual blocks) -----------------
        self.encoder_stages = nn.ModuleList()
        for idx in range(self.num_stages):
            in_ch = self.stem_channels if idx == 0 else self.encoder_channels[idx - 1]
            out_ch = self.encoder_channels[idx]
            stride = stride_to_int(self.down_strides[idx])

            self.encoder_stages.append(
                ChannelDepthEncoderStageWithRes(
                    in_ch=in_ch,
                    out_ch=out_ch,
                    stride=stride,
                    reduction_ratio=reduction_ratio,
                    depth_kernel=depth_kernel,
                    num_res_blocks=num_res_blocks,  # NEW in V2
                )
            )

        # ----------------- BOTTLENECK (ChannelDepth V2 with residual blocks) -----------------
        self.bottleneck = ChannelDepthEncoderStageWithRes(
            in_ch=self.encoder_channels[self.num_stages - 1],
            out_ch=self.encoder_channels[self.num_stages],
            stride=stride_to_int(self.down_strides[self.num_stages]),
            reduction_ratio=reduction_ratio,
            depth_kernel=depth_kernel,
            num_res_blocks=num_res_blocks,  # NEW in V2
        )

        # ----------------- SKIP FUSION -----------------
        self.skip_fusion_modules = build_skip_fusion_modules(
            skip_mode=skip_mode,
            encoder_channels=self.encoder_channels[:self.num_stages],
            num_stages=self.num_stages,
        )

        # ----------------- DECODER (ChannelDepth V2 with residual blocks) -----------------
        self.upsample_stages = nn.ModuleList()
        self.fusion_stages = nn.ModuleList()

        for idx in range(self.num_stages):
            enc_idx = self.num_stages - idx - 1
            up_in = self.encoder_channels[enc_idx + 1]
            up_out = self.encoder_channels[enc_idx]
            upsample_stride = stride_to_int(self.down_strides[enc_idx + 1])

            self.upsample_stages.append(
                DepthWiseSeparableConvTranspose3DV2(
                    in_channels=up_in,
                    out_channels=up_out,
                    kernel_size=2,
                    stride=upsample_stride,
                    norm_type=norm_type,
                )
            )

            fusion_in_ch = up_out * 2 if skip_mode == 'concat' else up_out
            self.fusion_stages.append(
                ChannelDepthEncoderStageWithRes(
                    in_ch=fusion_in_ch,
                    out_ch=up_out,
                    stride=1,
                    reduction_ratio=reduction_ratio,
                    depth_kernel=depth_kernel,
                    num_res_blocks=num_res_blocks,
                )
            )

        # ----------------- HEAD -----------------
        self.head = nn.Conv3d(self.encoder_channels[0], num_classes, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        # Decoder
        for idx, (upsample, fusion, skip) in enumerate(zip(self.upsample_stages, self.fusion_stages, reversed(skips))):
            x = upsample(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            if self.skip_mode == 'concat':
                x = torch.cat([x, skip], dim=1)
            else:
                x = self.skip_fusion_modules[idx](x, skip)
            x = fusion(x)

        # Tail
        x = self.decoder_stem(x)

        # Final spatial restore
        if x.shape[2:] != input_spatial:
            x = F.interpolate(x, size=input_spatial, mode='trilinear', align_corners=False)

        # Logits
        return self.head(x)

    def summary(self, verbose: bool = True) -> dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        if verbose:
            print("=" * 100)
            print(f"{'ChannelDepth-UNet with Residual Blocks (with Residual Blocks)':^100}")
            print("=" * 100)
            print(f"\nArchitecture: ChannelDepth attention + {self.num_res_blocks} residual blocks per stage")
            print(f"Encoder stages: {self.num_stages}")
            print(f"Channel progression: {self.encoder_channels}")
            print(f"Reduction ratio: {self.reduction_ratio}")
            print(f"Depth kernel: {self.depth_kernel}")
            print(f"Normalization: {self.norm_type}")
            print(f"Depth per stage: ~{1 + self.num_res_blocks * 2 + 1} conv layers")
            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print("=" * 100)

        return {"total_params": total_params, "trainable_params": trainable_params}
