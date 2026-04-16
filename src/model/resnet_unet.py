"""
ResNet-UNet: Pure Residual U-Net with SE Attention only at Bottleneck.

A baseline ResNet-style UNet without attention mechanisms in encoder/decoder stages.
Only uses SE attention at the bottleneck to provide minimal attention guidance.

Architecture:
- Encoder: downconv → resblock (NO attention)
- Decoder: upsample → concat → resblock (NO attention)
- Bottleneck: downconv → resblock → SE attention

This serves as a baseline to compare against attention-heavy models (SE, GELAN, ChannelDepth).
"""
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.depthwise_res_block import DepthwiseResBlock3D
from model.network_building_block.se_net import SqueezeExtensionBlock3D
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


class ResBlockStage(nn.Module):
    """
    Wrapper for residual blocks that exposes out_ch for deep supervision compatibility.

    Deep supervision needs to know the output channels of each fusion stage to register hooks.
    """
    def __init__(self, res_blocks: nn.Sequential, out_channels: int):
        super().__init__()
        self.res_blocks = res_blocks
        self.out_ch = out_channels  # Expose for deep supervision

    def forward(self, x):
        return self.res_blocks(x)


class ResNetUNet(nn.Module):
    """
    Pure Residual U-Net with SE attention only at bottleneck.

    Minimalist design with no attention in encoder/decoder, only residual blocks
    for depth. SE attention at bottleneck provides global context.

    Args:
        in_channels: Number of input channels (default: 1 for CT/MRI)
        num_classes: Number of output segmentation classes
        stem_kernel_size: Stem convolution kernel size
        stem_stride: Stem convolution stride
        encoder_channels: Channel dimensions for encoder stages (default: [64, 128, 256, 512])
        down_strides: Downsampling strides for each stage
        norm_type: Normalization type ("batch" or "instance")
        num_res_blocks: Number of residual blocks per stage (default: 2)
                       - 1 block = +2 conv layers/stage (total 3-4 layers)
                       - 2 blocks = +4 conv layers/stage (total 5-6 layers)
        bottleneck_reduction: SE block reduction ratio at bottleneck (default: 16)
        metadata: MRI volume metadata for reference

    Shape:
        - Input: (B, in_channels, D, H, W)
        - Output: (B, num_classes, D, H, W)

    Example:
        >>> model = ResNetUNet(in_channels=1, num_classes=2, num_res_blocks=2)
        >>> x = torch.randn(2, 1, 64, 128, 128)
        >>> out = model(x)  # (2, 2, 64, 128, 128)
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
        bottleneck_reduction: int = 16,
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
        self.num_res_blocks = num_res_blocks
        self.bottleneck_reduction = bottleneck_reduction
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

        # ----------------- ENCODER (Pure ResNet: downconv → resblocks) -----------------
        self.encoder_down = nn.ModuleList()
        self.encoder_res = nn.ModuleList()

        for idx in range(self.num_stages):
            in_ch = self.stem_channels if idx == 0 else self.encoder_channels[idx - 1]
            out_ch = self.encoder_channels[idx]
            stride = stride_to_int(self.down_strides[idx])

            # Downsampling convolution
            self.encoder_down.append(
                DepthWiseSeparableConv3D(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=3,
                    padding=1,
                    stride=stride,
                )
            )

            # Residual blocks (NO attention)
            self.encoder_res.append(
                nn.Sequential(*[
                    DepthwiseResBlock3D(
                        in_channels=out_ch,
                        out_channels=out_ch,
                    )
                    for _ in range(num_res_blocks)
                ])
            )

        # ----------------- BOTTLENECK (ResNet + SE attention) -----------------
        self.bottleneck_down = DepthWiseSeparableConv3D(
            in_channels=self.encoder_channels[self.num_stages - 1],
            out_channels=self.encoder_channels[self.num_stages],
            kernel_size=3,
            padding=1,
            stride=stride_to_int(self.down_strides[self.num_stages]),
        )

        self.bottleneck_res = nn.Sequential(*[
            DepthwiseResBlock3D(
                in_channels=self.encoder_channels[self.num_stages],
                out_channels=self.encoder_channels[self.num_stages],
            )
            for _ in range(num_res_blocks)
        ])

        # SE attention ONLY at bottleneck (global context)
        self.bottleneck_se = SqueezeExtensionBlock3D(
            in_channels=self.encoder_channels[self.num_stages],
            reduction_ratio=bottleneck_reduction,
        )

        # ----------------- DECODER (Pure ResNet: upsample → concat → resblocks) -----------------
        self.decoder_up = nn.ModuleList()
        self.decoder_res = nn.ModuleList()

        for idx in range(self.num_stages):
            enc_idx = self.num_stages - idx - 1
            up_in = self.encoder_channels[enc_idx + 1]
            up_out = self.encoder_channels[enc_idx]
            upsample_stride = stride_to_int(self.down_strides[enc_idx + 1])

            # Upsampling
            self.decoder_up.append(
                DepthWiseSeparableConvTranspose3DV2(
                    in_channels=up_in,
                    out_channels=up_out,
                    kernel_size=2,
                    stride=upsample_stride,
                    norm_type=norm_type,
                )
            )

            # Residual blocks after concatenation (NO attention)
            # First block reduces channels from up_out*2 (after concat) to up_out
            res_blocks = [
                DepthwiseResBlock3D(
                    in_channels=up_out * 2,  # After concat
                    out_channels=up_out,
                )
            ]

            # Remaining blocks maintain up_out channels
            res_blocks.extend([
                DepthwiseResBlock3D(
                    in_channels=up_out,
                    out_channels=up_out,
                )
                for _ in range(num_res_blocks - 1)
            ])

            # Wrap in ResBlockStage to expose out_channels for deep supervision
            self.decoder_res.append(ResBlockStage(nn.Sequential(*res_blocks), out_channels=up_out))

        # Alias for deep supervision compatibility
        # Deep supervision expects self.fusion_stages to register hooks
        self.fusion_stages = self.decoder_res

        # ----------------- HEAD -----------------
        self.head = nn.Conv3d(self.encoder_channels[0], num_classes, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ResNet-UNet.

        Args:
            x: Input tensor (B, in_channels, D, H, W)

        Returns:
            Output segmentation logits (B, num_classes, D, H, W)
        """
        input_spatial = x.shape[2:]

        # Stem
        x = self.stem(x)

        # Encoder with skip connections
        skips = []
        for down, res in zip(self.encoder_down, self.encoder_res):
            x = down(x)
            x = res(x)
            skips.append(x)

        # Bottleneck with SE attention
        x = self.bottleneck_down(x)
        x = self.bottleneck_res(x)
        x = self.bottleneck_se(x)  # Only SE attention here

        # Decoder
        for up, res, skip in zip(self.decoder_up, self.decoder_res, reversed(skips)):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = res(x)  # ResBlock after concat (NO attention)

        # Tail
        x = self.decoder_stem(x)

        # Final spatial restore
        if x.shape[2:] != input_spatial:
            x = F.interpolate(x, size=input_spatial, mode='trilinear', align_corners=False)

        # Logits
        return self.head(x)

    def summary(self, verbose: bool = True) -> dict[str, Any]:
        """Print model summary."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        if verbose:
            print("=" * 100)
            print(f"{'ResNet-UNet (SE Attention Only at Bottleneck)':^100}")
            print("=" * 100)
            print(f"\nArchitecture: Pure ResNet + SE bottleneck attention")
            print(f"Encoder: downconv → {self.num_res_blocks} residual blocks (NO attention)")
            print(f"Decoder: upsample → concat → {self.num_res_blocks} residual blocks (NO attention)")
            print(f"Bottleneck: downconv → {self.num_res_blocks} residual blocks → SE attention")
            print(f"\nEncoder stages: {self.num_stages}")
            print(f"Channel progression: {self.encoder_channels}")
            print(f"SE reduction ratio (bottleneck): {self.bottleneck_reduction}")
            print(f"Normalization: {self.norm_type}")
            print(f"Depth per stage: ~{1 + self.num_res_blocks * 2} conv layers")
            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print("=" * 100)

        return {"total_params": total_params, "trainable_params": trainable_params}
