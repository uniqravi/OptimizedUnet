"""
SE-UNet: U-Net with all Squeeze-Excitation blocks.

All encoder and decoder fusion stages use SE (Squeeze-and-Excitation) attention blocks.
Efficient channel-wise attention mechanism.
"""
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class SEUNet(nn.Module):
    """
    U-Net with all Squeeze-Excitation blocks.

    Uses SE attention at all encoder and decoder fusion stages for
    adaptive channel-wise feature recalibration.
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        stem_kernel_size: _int_scale_or_tuple_3t | None = (1, 3, 3),
        stem_stride: _int_scale_or_tuple_3t = 1,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        down_strides: Sequence[_int_scale_or_tuple_3t] | None = None,
        reduction_ratio: int = 8,
        norm_type: str = "batch",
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

        # ----------------- ENCODER (ALL SE) -----------------
        self.encoder_stages = nn.ModuleList()
        for idx in range(self.num_stages):
            in_ch = self.stem_channels if idx == 0 else self.encoder_channels[idx - 1]
            out_ch = self.encoder_channels[idx]
            stride = stride_to_int(self.down_strides[idx])

            self.encoder_stages.append(
                SeEncoderStage(
                    in_ch=in_ch,
                    out_ch=out_ch,
                    stride=stride,
                    reduction_ratio=reduction_ratio,
                )
            )

        # ----------------- BOTTLENECK (SE) -----------------
        self.bottleneck = SeEncoderStage(
            in_ch=self.encoder_channels[self.num_stages - 1],
            out_ch=self.encoder_channels[self.num_stages],
            stride=stride_to_int(self.down_strides[self.num_stages]),
            reduction_ratio=reduction_ratio,
        )

        # ----------------- SKIP FUSION -----------------
        self.skip_fusion_modules = build_skip_fusion_modules(
            skip_mode=skip_mode,
            encoder_channels=self.encoder_channels[:self.num_stages],
            num_stages=self.num_stages,
        )

        # ----------------- DECODER (Fixed Upsample + SE Fusion) -----------------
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
                SeEncoderStage(
                    in_ch=fusion_in_ch,
                    out_ch=up_out,
                    stride=1,
                    reduction_ratio=reduction_ratio,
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
            print(f"{'SE-UNet (All Squeeze-Excitation Blocks)':^100}")
            print("=" * 100)
            print(f"\nArchitecture: All stages use SE (Squeeze-Excitation) attention")
            print(f"Encoder stages: {self.num_stages}")
            print(f"Channel progression: {self.encoder_channels}")
            print(f"Reduction ratio: {self.reduction_ratio}")
            print(f"Normalization: {self.norm_type}")
            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print("=" * 100)

        return {"total_params": total_params, "trainable_params": trainable_params}
