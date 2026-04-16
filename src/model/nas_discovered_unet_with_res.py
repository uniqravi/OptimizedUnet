"""
NAS-Discovered-UNet with Residual Blocks: Configurable architecture with depth control.

Improvements over V1:
- Adds configurable number of DepthwiseResBlock3D per stage (num_res_blocks parameter)
- Increased depth: 3-6 conv layers per stage (vs 1 in v1)
- Better gradient flow through residual connections
- Configurable number of encoder stages (≥4)

Core NAS-discovered architecture (first 3 stages + bottleneck):
- Encoder Stage 0: GELAN (65.5% confidence)
- Encoder Stage 1: SE (39.8% confidence)
- Encoder Stage 2: GELAN (38.6% confidence)
- Bottleneck: DepthChannelSE (55.4% confidence)
- Decoder Fusion 0: GELAN (41.6% confidence)
- Decoder Fusion 1: SE (42.8% confidence)
- Decoder Fusion 2: SE (53.8% confidence)

Configurable Extension (middle stages):
- Extra encoder stages: GELAN with residual blocks
- Extra decoder stages: SE with residual blocks

Examples:
  [64, 128, 256, 512]           → 4 stages (all NAS-discovered)
  [64, 128, 256, 320, 512]      → 5 stages (first 3 + 1 extra + bottleneck)
  [32, 64, 128, 256, 320, 512]  → 6 stages (first 3 + 2 extra + bottleneck)
"""
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.unet_architecture.channel_depth_encoder_stage_v2 import ChannelDepthEncoderStageWithRes
from model.unet_architecture.gelan_encoder_stage_v2 import GLENEncoderStageWithRes
from model.unet_architecture.se_encoder_stage_v2 import SeEncoderStageWithRes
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


class NASDiscoveredUNetWithRes(nn.Module):
    """
    NAS-Discovered U-Net V2 with configurable depth via residual blocks.

    Mixed architecture combining GELAN, SE, and ChannelDepthWise blocks
    at specific stages based on NAS V2 search results, with added depth
    through configurable number of residual blocks per stage.

    Args:
        in_channels: Number of input channels (default: 1 for CT/MRI)
        num_classes: Number of output segmentation classes
        stem_kernel_size: Stem convolution kernel size
        stem_stride: Stem convolution stride
        encoder_channels: Channel dimensions for encoder stages (must be exactly 4: [64, 128, 256, 512])
        down_strides: Downsampling strides for each stage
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
        norm_type: str = "batch",
        num_res_blocks: int = 2,
        skip_mode: str = "fusion",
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
        self.num_res_blocks = num_res_blocks
        self.skip_mode = skip_mode

        # Number of stages: total channels - 1 (last is bottleneck)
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

        # First 3 stages: NAS-discovered architecture with residual blocks
        # Stage 0: GELAN V2 (65.5% confidence)
        self.encoder_stages.append(
            GLENEncoderStageWithRes(
                in_ch=self.stem_channels,
                out_ch=self.encoder_channels[0],
                stride=stride_to_int(self.down_strides[0]),
                split_ratio=0.5,
                num_res_blocks=num_res_blocks,
            )
        )

        # Stage 1: SE V2 (39.8% confidence)
        self.encoder_stages.append(
            SeEncoderStageWithRes(
                in_ch=self.encoder_channels[0],
                out_ch=self.encoder_channels[1],
                stride=stride_to_int(self.down_strides[1]),
                reduction_ratio=8,
                num_res_blocks=num_res_blocks,
            )
        )

        # Stage 2: GELAN V2 (38.6% confidence)
        self.encoder_stages.append(
            GLENEncoderStageWithRes(
                in_ch=self.encoder_channels[1],
                out_ch=self.encoder_channels[2],
                stride=stride_to_int(self.down_strides[2]),
                split_ratio=0.5,
                num_res_blocks=num_res_blocks,
            )
        )

        # Extra stages (if any): GELAN V2 blocks
        for i in range(3, self.num_encoder_stages):
            self.encoder_stages.append(
                GLENEncoderStageWithRes(
                    in_ch=self.encoder_channels[i - 1],
                    out_ch=self.encoder_channels[i],
                    stride=stride_to_int(self.down_strides[i]),
                    split_ratio=0.5,
                    num_res_blocks=num_res_blocks,
                )
            )

        # ----------------- BOTTLENECK: DepthChannelSE V2 (NAS-discovered) -----------------
        self.bottleneck = ChannelDepthEncoderStageWithRes(
            in_ch=self.encoder_channels[self.num_encoder_stages - 1],
            out_ch=self.encoder_channels[self.num_encoder_stages],  # Last channel (bottleneck)
            stride=stride_to_int(self.down_strides[self.num_encoder_stages]),
            reduction_ratio=8,
            depth_kernel=3,
            num_res_blocks=num_res_blocks,
        )

        # ----------------- SKIP FUSION -----------------
        self.skip_fusion_modules = build_skip_fusion_modules(
            skip_mode=skip_mode,
            encoder_channels=self.encoder_channels[:self.num_encoder_stages],
            num_stages=self.num_encoder_stages,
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

            # Fusion stage: concat doubles channels, fusion modes keep channels
            fusion_in_ch = up_out_ch * 2 if skip_mode == 'concat' else up_out_ch

            # Determine fusion block type
            if decoder_idx < self.num_extra_stages:
                # Extra decoder stages: SE V2 blocks
                self.fusion_stages.append(
                    SeEncoderStageWithRes(
                        in_ch=fusion_in_ch,
                        out_ch=up_out_ch,
                        stride=1,
                        reduction_ratio=8,
                        num_res_blocks=num_res_blocks,
                    )
                )
            else:
                # Last 3 decoder stages: NAS-discovered
                # These correspond to first 3 encoder stages
                relative_idx = decoder_idx - self.num_extra_stages

                if relative_idx == 0:
                    # Decoder stage 0 (after extra stages): GELAN V2 (41.6% confidence)
                    self.fusion_stages.append(
                        GLENEncoderStageWithRes(
                            in_ch=fusion_in_ch,
                            out_ch=up_out_ch,
                            stride=1,
                            split_ratio=0.5,
                            num_res_blocks=num_res_blocks,
                        )
                    )
                elif relative_idx == 1:
                    # Decoder stage 1: SE V2 (42.8% confidence)
                    self.fusion_stages.append(
                        SeEncoderStageWithRes(
                            in_ch=fusion_in_ch,
                            out_ch=up_out_ch,
                            stride=1,
                            reduction_ratio=8,
                            num_res_blocks=num_res_blocks,
                        )
                    )
                else:  # relative_idx == 2
                    # Decoder stage 2: SE V2 (53.8% confidence)
                    self.fusion_stages.append(
                        SeEncoderStageWithRes(
                            in_ch=fusion_in_ch,
                            out_ch=up_out_ch,
                            stride=1,
                            reduction_ratio=8,
                            num_res_blocks=num_res_blocks,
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
        Forward pass through configurable NAS-discovered U-Net with residual blocks.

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

            # Skip connection fusion
            skip = encoder_features[encoder_idx]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            if self.skip_mode == 'concat':
                x = torch.cat([x, skip], dim=1)
            else:
                x = self.skip_fusion_modules[decoder_idx](x, skip)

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

    def summary(self, verbose: bool = True) -> dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        if verbose:
            print("=" * 100)
            print(f"{'NAS-Discovered-UNet with Residual Blocks':^100}")
            print("=" * 100)
            print(f"\nArchitecture: NAS-discovered mixed attention + {self.num_res_blocks} residual blocks per stage")
            print(f"Encoder stages: {self.num_encoder_stages}")
            print(f"Channel progression: {self.encoder_channels}")

            # Calculate operation distribution
            total_ops = self.num_encoder_stages * 2 + 1  # encoder + decoder + bottleneck
            gelan_count = 2 + self.num_extra_stages  # First 3: GELAN at 0,2 + extra encoder stages
            se_count = 1 + self.num_extra_stages * 2  # First 3: SE at 1 + extra at both encoder/decoder
            channel_depth_count = 1  # Bottleneck only

            gelan_pct = (gelan_count / total_ops) * 100
            se_pct = (se_count / total_ops) * 100
            channel_depth_pct = (channel_depth_count / total_ops) * 100

            print(f"Operation distribution:")
            print(f"  - GELAN: {gelan_count} stages ({gelan_pct:.1f}%)")
            print(f"    • NAS-discovered: Encoder 0, 2 + Decoder Fusion 0")
            if self.num_extra_stages > 0:
                print(f"    • Extra: {self.num_extra_stages} encoder stages")
            print(f"  - SE: {se_count} stages ({se_pct:.1f}%)")
            print(f"    • NAS-discovered: Encoder 1 + Decoder Fusion 1, 2")
            if self.num_extra_stages > 0:
                print(f"    • Extra: {self.num_extra_stages} decoder stages")
            print(f"  - ChannelDepth: Bottleneck ({channel_depth_pct:.1f}%)")
            print(f"Normalization: {self.norm_type}")
            print(f"Depth per stage: ~{1 + self.num_res_blocks * 2 + 1} conv layers")
            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print("=" * 100)

        return {"total_params": total_params, "trainable_params": trainable_params}
