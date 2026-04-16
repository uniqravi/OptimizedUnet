"""
NAS-Discovered-UNet: U-Net with configurable architecture based on NAS V2.

Core NAS-discovered architecture (first 3 stages + bottleneck):
- Encoder Stage 0: GELAN (65.5% confidence)
- Encoder Stage 1: SE (39.8% confidence)
- Encoder Stage 2: GELAN (38.6% confidence)
- Bottleneck: DepthChannelSE (55.4% confidence)
- Decoder Fusion 0: GELAN (41.6% confidence)
- Decoder Fusion 1: SE (42.8% confidence)
- Decoder Fusion 2: SE (53.8% confidence)

Configurable Extension (middle stages between stage 2 and bottleneck):
- Extra encoder stages: GELAN blocks
- Extra decoder stages: SE blocks

Examples:
  [64, 128, 256, 512]           → 4 stages (all NAS-discovered)
  [64, 128, 256, 320, 512]      → 5 stages (first 3 + 1 extra + bottleneck)
  [32, 64, 128, 256, 320, 320]  → 6 stages (first 3 + 2 extra + bottleneck)

Performance during NAS search: Dice 0.1782 (49% better than V1)
"""
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.unet_architecture.channel_depth_encoder_stage import ChannelDepthEncoderStage
from model.unet_architecture.gelan_encoder_stage import GLENEncoderStage
from model.unet_architecture.se_encoder_stage import SeEncoderStage
from model.network_building_block.dw_sep_conv_transpose import DepthWiseSeparableConvTranspose3DV2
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


class NASDiscoveredUNet(nn.Module):
    """
    U-Net with configurable NAS-discovered architecture.

    Core architecture (first 3 stages + bottleneck) uses NAS-discovered operations.
    Additional middle stages use GELAN (encoder) and SE (decoder) blocks.

    Architecture pattern:
      encoder_channels = [ch0, ch1, ch2, ..., chN-1, chN]
      - Stage 0-2 (ch0, ch1, ch2): NAS-discovered (GELAN, SE, GELAN)
      - Stage 3 to N-1: Extra stages (GELAN encoder, SE decoder)
      - Stage N: Bottleneck (DepthChannelSE)

    Args:
        encoder_channels: Channel progression, minimum 4 stages required
                         e.g., (64, 128, 256, 512) for base 4-stage
                              (32, 64, 128, 256, 320, 320) for extended 6-stage
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        stem_kernel_size: _int_scale_or_tuple_3t | None = (1, 3, 3),
        stem_stride: _int_scale_or_tuple_3t = 1,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        down_strides: Sequence[_int_scale_or_tuple_3t] | None = None,
        norm_type: str = "batch",
        *,
        metadata: dict[str, Any] = MRI_VOLUME_METADATA,
    ) -> None:
        super().__init__()

        if len(encoder_channels) < 4:
            raise ValueError(
                f"NAS-Discovered architecture requires at least 4 encoder channels "
                f"(3 NAS stages + bottleneck). Got {len(encoder_channels)}."
            )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.stem_channels = self.encoder_channels[0]
        self.metadata = dict(metadata)
        self.norm_type = norm_type

        # Number of stages: total channels - 1 (last is bottleneck)
        # e.g., [64, 128, 256, 512] → 3 encoder stages + 1 bottleneck
        # e.g., [64, 128, 256, 320, 512] → 4 encoder stages + 1 bottleneck
        self.num_encoder_stages = len(encoder_channels) - 1
        self.num_extra_stages = max(0, self.num_encoder_stages - 3)  # Stages beyond first 3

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

        # Stride schedule: num_encoder_stages + 1 bottleneck
        num_strides_needed = self.num_encoder_stages + 1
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

        # ----------------- ENCODER -----------------
        self.encoder_stages = nn.ModuleList()

        # First 3 stages: NAS-discovered architecture
        # Stage 0: GELAN (65.5% confidence)
        self.encoder_stages.append(
            GLENEncoderStage(
                in_ch=self.stem_channels,
                out_ch=self.encoder_channels[0],
                stride=stride_to_int(self.down_strides[0]),
                split_ratio=0.5,
            )
        )

        # Stage 1: SE (39.8% confidence)
        self.encoder_stages.append(
            SeEncoderStage(
                in_ch=self.encoder_channels[0],
                out_ch=self.encoder_channels[1],
                stride=stride_to_int(self.down_strides[1]),
                reduction_ratio=8,
            )
        )

        # Stage 2: GELAN (38.6% confidence)
        self.encoder_stages.append(
            GLENEncoderStage(
                in_ch=self.encoder_channels[1],
                out_ch=self.encoder_channels[2],
                stride=stride_to_int(self.down_strides[2]),
                split_ratio=0.5,
            )
        )

        # Extra stages (if any): GELAN blocks
        for i in range(3, self.num_encoder_stages):
            self.encoder_stages.append(
                GLENEncoderStage(
                    in_ch=self.encoder_channels[i - 1],
                    out_ch=self.encoder_channels[i],
                    stride=stride_to_int(self.down_strides[i]),
                    split_ratio=0.5,
                )
            )

        # ----------------- BOTTLENECK: DepthChannelSE (NAS-discovered) -----------------
        self.bottleneck = ChannelDepthEncoderStage(
            in_ch=self.encoder_channels[self.num_encoder_stages - 1],
            out_ch=self.encoder_channels[self.num_encoder_stages],  # Last channel (bottleneck)
            stride=stride_to_int(self.down_strides[self.num_encoder_stages]),
            reduction_ratio=8,
            depth_kernel=3,
        )

        # ----------------- DECODER -----------------
        self.upsample_stages = nn.ModuleList()
        self.fusion_stages = nn.ModuleList()

        # Decoder processes in reverse order
        # decoder_idx=0 corresponds to encoder_idx=num_encoder_stages-1
        for decoder_idx in range(self.num_encoder_stages):
            encoder_idx = self.num_encoder_stages - decoder_idx - 1

            # Upsample from current level to previous encoder level
            up_in_ch = self.encoder_channels[encoder_idx + 1]  # From deeper level
            up_out_ch = self.encoder_channels[encoder_idx]     # To current level
            upsample_stride = stride_to_int(self.down_strides[encoder_idx + 1])

            self.upsample_stages.append(
                DepthWiseSeparableConvTranspose3DV2(
                    in_channels=up_in_ch,
                    out_channels=up_out_ch,
                    kernel_size=2,
                    stride=upsample_stride,
                    norm_type=norm_type,
                )
            )

            # Fusion stage: concatenate with skip connection
            fusion_in_ch = up_out_ch * 2  # Upsampled + skip connection

            # Determine fusion block type
            if decoder_idx < self.num_extra_stages:
                # Extra decoder stages: SE blocks
                self.fusion_stages.append(
                    SeEncoderStage(
                        in_ch=fusion_in_ch,
                        out_ch=up_out_ch,
                        stride=1,
                        reduction_ratio=8,
                    )
                )
            else:
                # Last 3 decoder stages: NAS-discovered
                # These correspond to first 3 encoder stages
                relative_idx = decoder_idx - self.num_extra_stages

                if relative_idx == 0:
                    # Decoder stage 0 (after extra stages): GELAN (41.6% confidence)
                    self.fusion_stages.append(
                        GLENEncoderStage(
                            in_ch=fusion_in_ch,
                            out_ch=up_out_ch,
                            stride=1,
                            split_ratio=0.5,
                        )
                    )
                elif relative_idx == 1:
                    # Decoder stage 1: SE (42.8% confidence)
                    self.fusion_stages.append(
                        SeEncoderStage(
                            in_ch=fusion_in_ch,
                            out_ch=up_out_ch,
                            stride=1,
                            reduction_ratio=8,
                        )
                    )
                else:  # relative_idx == 2
                    # Decoder stage 2: SE (53.8% confidence)
                    self.fusion_stages.append(
                        SeEncoderStage(
                            in_ch=fusion_in_ch,
                            out_ch=up_out_ch,
                            stride=1,
                            reduction_ratio=8,
                        )
                    )

        # Expose out_ch for deep supervision compatibility
        for idx, stage in enumerate(self.fusion_stages):
            encoder_idx = self.num_encoder_stages - idx - 1
            stage.out_ch = self.encoder_channels[encoder_idx]

        # ----------------- HEAD -----------------
        self.head = nn.Conv3d(self.encoder_channels[0], num_classes, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through configurable NAS-discovered U-Net.

        Args:
            x: Input tensor (B, in_channels, D, H, W)

        Returns:
            Segmentation output (B, num_classes, D, H, W)
        """
        input_spatial = x.shape[2:]

        # Stem
        x = self.stem(x)

        # Encoder with skip connections
        encoder_features = []
        for encoder_stage in self.encoder_stages:
            x = encoder_stage(x)
            encoder_features.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder with skip connections (reverse order)
        for decoder_idx in range(self.num_encoder_stages):
            encoder_idx = self.num_encoder_stages - decoder_idx - 1

            # Upsample
            x = self.upsample_stages[decoder_idx](x)

            # Concatenate with skip connection
            skip = encoder_features[encoder_idx]
            x = torch.cat([x, skip], dim=1)

            # Fusion
            x = self.fusion_stages[decoder_idx](x)

        # Decoder stem
        x = self.decoder_stem(x)

        # Upsample to match input spatial size if needed
        if x.shape[2:] != input_spatial:
            x = F.interpolate(
                x,
                size=input_spatial,
                mode='trilinear',
                align_corners=False
            )

        # Head
        x = self.head(x)

        return x
