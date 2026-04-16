"""
NAS Supernet V2: Simplified architecture search with fixed upsampling.

Key differences from V1:
- V1: Both decoder upsampling AND fusion blocks are MixedOps (10 total)
- V2: Only encoder + bottleneck + decoder fusion are MixedOps (7 total)
- V2: Upsampling uses fixed depthwise separable transpose convolution

Benefits of V2:
1. Fewer architecture parameters (7 vs 10 MixedOps)
2. Smaller search space → less overfitting on validation set
3. Faster architecture search convergence
4. Fixed upsampling is computationally efficient (depthwise separable)
5. Search focuses on semantic feature processing, not geometric upsampling
"""
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.nas.mix_op import MixedOp, OperationChoice
from model.nas.nas_helper import (
    _int_shape_5d,
    _int_scale_or_tuple_3t,
    stride_to_int,
    conv3d_output_shape,
    conv3d_flops,
    convtranspose3d_output_shape,
)
from model.unet_architecture.channel_depth_encoder_stage import ChannelDepthEncoderStage
from model.unet_architecture.gelan_encoder_stage import GLENEncoderStage
from model.unet_architecture.se_encoder_stage import SeEncoderStage
from model.network_building_block.dw_sep_conv_transpose import DepthWiseSeparableConvTranspose3DV2
from model.network_building_block.skip_fusion import build_skip_fusion_modules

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


def _build_encoder_candidates() -> list[OperationChoice]:
    """Build encoder operation candidates for NAS search."""
    return [
        OperationChoice(
            name="se",
            factory=lambda in_ch, out_ch, stride, reduction_ratio: SeEncoderStage(
                in_ch=in_ch,
                out_ch=out_ch,
                stride=stride_to_int(stride),
                reduction_ratio=reduction_ratio,
            ),
            kwargs={"reduction_ratio": 8},
        ),
        OperationChoice(
            name="gelan",
            factory=lambda in_ch, out_ch, stride, split_ratio: GLENEncoderStage(
                in_ch=in_ch,
                out_ch=out_ch,
                stride=stride_to_int(stride),
                split_ratio=split_ratio,
            ),
            kwargs={"split_ratio": 0.5},
        ),
        OperationChoice(
            name="depth_channel_se",
            factory=lambda in_ch, out_ch, stride, reduction_ratio, depth_kernel: ChannelDepthEncoderStage(
                in_ch=in_ch,
                out_ch=out_ch,
                stride=stride_to_int(stride),
                reduction_ratio=reduction_ratio,
                depth_kernel=depth_kernel,
            ),
            kwargs={"reduction_ratio": 8, "depth_kernel": 3},
        ),
    ]


def _build_fusion_candidates() -> list[OperationChoice]:
    """
    Build decoder fusion block candidates (same as encoder operations).

    These process concatenated features: [upsampled, skip_connection]
    """
    return _build_encoder_candidates()


class NasSearchSuperUnetV2(nn.Module):
    """
    NAS Supernet V2: Simplified search space with fixed upsampling.

    Architecture:
        - Encoder stages: MixedOp (search for best operation)
        - Bottleneck: MixedOp (search for best operation)
        - Decoder upsampling: Fixed depthwise separable transpose conv
        - Decoder fusion: MixedOp (search for best operation after concat)

    Total MixedOps:
        - V1: 10 (3 encoder + 1 bottleneck + 3 decoder_up + 3 decoder_fusion)
        - V2: 7 (3 encoder + 1 bottleneck + 3 decoder_fusion)
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        stem_kernel_size: _int_scale_or_tuple_3t | None = (1, 3, 3),
        stem_stride: _int_scale_or_tuple_3t = 1,
        stem_padding: _int_scale_or_tuple_3t = (0, 1, 1),
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        down_strides: Sequence[_int_scale_or_tuple_3t] | None = None,
        skip_mode: str = "fusion",
        *,
        metadata: dict[str, Any] = MRI_VOLUME_METADATA,
    ) -> None:
        super().__init__()

        if len(encoder_channels) < 2:
            raise ValueError("Provide at least two encoder stages (including bottleneck).")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.stem_channels = self.encoder_channels[0]
        self.metadata = dict(metadata)
        self.skip_mode = skip_mode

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
        stage_count = len(self.encoder_channels) - 1
        num_strides_needed = stage_count + 1
        default_stride = (2,) * num_strides_needed
        self.down_strides = list(down_strides or default_stride)
        if len(self.down_strides) != num_strides_needed:
            raise ValueError(
                f"Expected {num_strides_needed} down strides, received {len(self.down_strides)}."
            )

        # ----------------- STEM CELLS -----------------
        if self.stem_kernel_size is not None:
            second_kernel = (1, 1, 1)
            self.stem = nn.Sequential(
                nn.Conv3d(
                    in_channels, self.stem_channels,
                    kernel_size=self.stem_kernel_size, stride=1,
                    padding=tuple(k // 2 for k in self.stem_kernel_size),
                    bias=False
                ),
                nn.InstanceNorm3d(self.stem_channels, affine=True),
                nn.PReLU(self.stem_channels),
                nn.Conv3d(
                    self.stem_channels, self.stem_channels,
                    kernel_size=second_kernel, stride=self.stem_stride,
                    padding=tuple(k // 2 for k in second_kernel),
                    bias=False
                ),
                nn.InstanceNorm3d(self.stem_channels, affine=True),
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
                nn.InstanceNorm3d(self.stem_channels, affine=True),
                nn.PReLU(self.stem_channels),
            )
            self.decoder_stem = nn.Identity()

        # ----------------- NAS CANDIDATES -----------------
        encoder_candidates = _build_encoder_candidates()
        fusion_candidates = _build_fusion_candidates()

        # ----------------- ENCODER (MixedOp) -----------------
        self.down_ops = nn.ModuleList()
        for idx in range(stage_count):
            in_ch = self.stem_channels if idx == 0 else self.encoder_channels[idx - 1]
            out_ch = self.encoder_channels[idx]
            self.down_ops.append(
                MixedOp(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    stride=self.down_strides[idx],
                    candidates=encoder_candidates,
                )
            )

        # ----------------- BOTTLENECK (MixedOp) -----------------
        self.bottom_block = MixedOp(
            in_channels=self.encoder_channels[-2],
            out_channels=self.encoder_channels[-1],
            stride=self.down_strides[stage_count],
            candidates=encoder_candidates,
        )

        # ----------------- SKIP FUSION -----------------
        self.skip_fusion_modules = build_skip_fusion_modules(
            skip_mode=skip_mode,
            encoder_channels=self.encoder_channels[:stage_count],
            num_stages=stage_count,
        )

        # ----------------- DECODER (Fixed Upsample + MixedOp Fusion) -----------------
        self.up_ops = nn.ModuleList()  # Fixed upsampling (NOT MixedOp)
        self.dec_blocks = nn.ModuleList()  # MixedOp fusion blocks

        for idx in range(stage_count):
            enc_idx = stage_count - idx - 1
            up_in = self.encoder_channels[enc_idx + 1]
            up_out = self.encoder_channels[enc_idx]
            upsample_stride = stride_to_int(self.down_strides[enc_idx + 1])

            # Fixed depthwise separable upsampling (NOT searched)
            self.up_ops.append(
                DepthWiseSeparableConvTranspose3DV2(
                    in_channels=up_in,
                    out_channels=up_out,
                    kernel_size=2,
                    stride=upsample_stride,
                    norm_type="instance",  # InstanceNorm for batch_size=1
                )
            )

            # MixedOp fusion block (searched)
            fusion_in_ch = up_out * 2 if skip_mode == 'concat' else up_out
            self.dec_blocks.append(
                MixedOp(
                    in_channels=fusion_in_ch,
                    out_channels=up_out,
                    stride=1,
                    candidates=fusion_candidates,
                )
            )

        # ----------------- HEAD -----------------
        self.head = nn.Conv3d(self.encoder_channels[0], num_classes, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        input_spatial = x.shape[2:]

        # 1) Stem
        x = self.stem(x)

        # 2) Encoder path + skip capture
        skips: list[torch.Tensor] = []
        for down in self.down_ops:
            x = down(x, tau=tau)  # MixedOp
            skips.append(x)

        # 3) Bottleneck
        x = self.bottom_block(x, tau=tau)  # MixedOp

        # 4) Decoder: fixed upsample → align → skip fusion → MixedOp fusion
        for idx, (up, dec, skip) in enumerate(zip(self.up_ops, self.dec_blocks, reversed(skips))):
            x = up(x)  # Fixed depthwise separable upsampling
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            if self.skip_mode == 'concat':
                x = torch.cat([x, skip], dim=1)
            else:
                x = self.skip_fusion_modules[idx](x, skip)
            x = dec(x, tau=tau)  # MixedOp fusion

        # 5) Tail balancing
        x = self.decoder_stem(x)

        # 6) Final safety: exact spatial restore
        if x.shape[2:] != input_spatial:
            x = F.interpolate(x, size=input_spatial, mode='trilinear', align_corners=False)

        # 7) Logits
        return self.head(x)

    def expected_flops(self, input_shape: _int_shape_5d) -> torch.Tensor:
        """Calculate expected FLOPs (differentiable for architecture search)."""
        device = self.head.weight.device
        dtype = self.head.weight.dtype

        total = torch.zeros((), device=device, dtype=dtype)

        # Stem FLOPs
        if self.stem_kernel_size is not None:
            k1 = self.stem_kernel_size
            p1 = tuple(k // 2 for k in k1)
            stem1_shape = conv3d_output_shape(input_shape, self.stem_channels, k1, (1, 1, 1), p1)
            total = total + torch.as_tensor(
                conv3d_flops(self.in_channels, self.stem_channels, k1, stem1_shape),
                device=device, dtype=dtype
            )
            k2 = (1, 1, 1)
            p2 = tuple(k // 2 for k in k2)
            stem2_shape = conv3d_output_shape(stem1_shape, self.stem_channels, k2, self.stem_stride, p2)
            total = total + torch.as_tensor(
                conv3d_flops(self.stem_channels, self.stem_channels, k2, stem2_shape),
                device=device, dtype=dtype
            )
            shape = stem2_shape
        else:
            k = (3, 3, 3)
            p = (1, 1, 1)
            stem_shape = conv3d_output_shape(input_shape, self.stem_channels, k, (1, 1, 1), p)
            total = total + torch.as_tensor(
                conv3d_flops(self.in_channels, self.stem_channels, k, stem_shape),
                device=device, dtype=dtype
            )
            shape = stem_shape

        # Encoder FLOPs (MixedOp - differentiable)
        skip_shapes: list[_int_shape_5d] = []
        for down in self.down_ops:
            flops, shape = down.expected_flops_and_output_shape(shape)
            total = total + flops
            skip_shapes.append(shape)

        # Bottleneck (MixedOp - differentiable)
        flops, shape = self.bottom_block.expected_flops_and_output_shape(shape)
        total = total + flops

        # Decoder (fixed upsample + MixedOp fusion)
        for up, dec, skip_shape in zip(self.up_ops, self.dec_blocks, reversed(skip_shapes)):
            # Fixed upsampling FLOPs (non-differentiable, just add constant)
            # Depthwise transpose: groups=in_channels
            up_in = shape[1]
            up_out = skip_shape[1]
            upsample_stride = 2  # Assuming stride=2 for upsampling

            # Depthwise transpose output shape
            up_shape = (
                shape[0],
                up_in,  # Depthwise keeps same channels
                shape[2] * upsample_stride,
                shape[3] * upsample_stride,
                shape[4] * upsample_stride,
            )
            # Depthwise transpose FLOPs: kernel_size=2, groups=up_in
            dw_flops = conv3d_flops(up_in, up_in, (2, 2, 2), up_shape) / up_in  # Divide by groups
            total = total + torch.as_tensor(dw_flops, device=device, dtype=dtype)

            # Pointwise 1x1x1 FLOPs
            pw_flops = conv3d_flops(up_in, up_out, (1, 1, 1), up_shape)
            total = total + torch.as_tensor(pw_flops, device=device, dtype=dtype)

            # Update shape after upsampling
            shape = (up_shape[0], up_out, *skip_shape[2:])

            # Fusion block FLOPs (MixedOp - differentiable)
            if self.skip_mode == 'concat':
                merged = (shape[0], shape[1] + skip_shape[1], *skip_shape[2:])
            else:
                merged = (shape[0], shape[1], *skip_shape[2:])
            flops, shape = dec.expected_flops_and_output_shape(merged)
            total = total + flops

        # Decoder stem (if present)
        if not isinstance(self.decoder_stem, nn.Identity):
            C = self.encoder_channels[0]
            kT = self.stem_stride
            outT = convtranspose3d_output_shape(shape, C, kT, kT, (0, 0, 0), (0, 0, 0))
            total = total + torch.as_tensor(
                conv3d_flops(C, C, kT, outT),
                device=device, dtype=dtype
            )
            k3 = self.stem_kernel_size
            p3 = tuple(k // 2 for k in k3)
            out3 = conv3d_output_shape(outT, C, k3, (1, 1, 1), p3)
            total = total + torch.as_tensor(
                conv3d_flops(C, C, k3, out3),
                device=device, dtype=dtype
            )
            shape = out3

        # Head
        head_out = conv3d_output_shape(shape, self.num_classes, (1, 1, 1), (1, 1, 1), (0, 0, 0))
        total = total + torch.as_tensor(
            conv3d_flops(self.encoder_channels[0], self.num_classes, (1, 1, 1), head_out),
            device=device, dtype=dtype
        )
        return total

    def arch_parameters(self) -> Iterable[nn.Parameter]:
        """
        Return only architecture parameters (alphas from MixedOps).

        V2 has 7 MixedOps:
        - 3 encoder stages
        - 1 bottleneck
        - 3 decoder fusion blocks
        """
        modules = (
            list(self.down_ops)
            + [self.bottom_block]
            + list(self.dec_blocks)  # Only fusion blocks, NOT up_ops
        )
        for module in modules:
            yield from module.arch_parameters()

    def weight_parameters(self) -> Iterable[nn.Parameter]:
        """Return only weight parameters (everything except alphas)."""
        for name, param in self.named_parameters():
            if "alphas" not in name:
                yield param

    def architecture_summary(self) -> dict[str, Any]:
        """Summarize current architecture choices with probabilities."""
        def summarize_op(op: MixedOp) -> dict[str, Any]:
            return {
                "selected": op.get_selected_op_name(),
                "candidates": op.describe_candidates(),
            }

        encoder = [
            {"stage": idx, **summarize_op(op)}
            for idx, op in enumerate(self.down_ops)
        ]

        fusion = [
            {"stage": idx, **summarize_op(op)}
            for idx, op in enumerate(self.dec_blocks)
        ]

        summary: dict[str, Any] = {
            "encoder": encoder,
            "bottleneck": summarize_op(self.bottom_block),
            "decoder_fusion": fusion,
            "decoder_upsample": "Fixed DepthWiseSeparableConvTranspose3DV2 (not searched)",
        }

        return summary

    def summary(self, input_shape: tuple[int, int, int, int, int] = (1, 1, 125, 448, 448), verbose: bool = True) -> dict[str, Any]:
        """Print architecture summary."""
        # Calculate parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        arch_params = sum(p.numel() for p in self.arch_parameters())
        weight_params = total_params - arch_params

        if verbose:
            print("=" * 100)
            print(f"{'NasSearchSuperUnetV2 Model Summary':^100}")
            print("=" * 100)
            print(f"\nArchitecture Design:")
            print(f"  - Encoder stages: MixedOp (NAS search)")
            print(f"  - Bottleneck: MixedOp (NAS search)")
            print(f"  - Decoder upsampling: Fixed DepthWiseSeparableConvTranspose3DV2 (InstanceNorm)")
            print(f"  - Decoder fusion: MixedOp (NAS search)")
            print(f"\nTotal MixedOps: {len(self.down_ops) + 1 + len(self.dec_blocks)}")
            print(f"  - Encoder: {len(self.down_ops)}")
            print(f"  - Bottleneck: 1")
            print(f"  - Decoder fusion: {len(self.dec_blocks)}")
            print(f"  - Decoder upsampling: 0 (fixed, not searched)")

            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print(f"  - Weight params: {weight_params:,}")
            print(f"  - Architecture params (alphas): {arch_params:,}")
            print(f"Non-trainable params: {total_params - trainable_params:,}")
            print("=" * 100)

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "weight_params": weight_params,
            "arch_params": arch_params,
            "total_mixed_ops": len(self.down_ops) + 1 + len(self.dec_blocks),
        }
