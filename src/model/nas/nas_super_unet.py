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
    conv3d_flops, convtranspose3d_output_shape,
)
from model.unet_architecture.channel_depth_encoder_stage import ChannelDepthEncoderStage
from model.unet_architecture.channel_depth_decoder_stage import ChannelDepthDecoderStage
from model.unet_architecture.gelan_encoder_stage import GLENEncoderStage
from model.unet_architecture.gelan_decoder_stage import GLENDecoderStage
from model.unet_architecture.se_decoder_stage import SeDecoderStage
from model.unet_architecture.se_encoder_stage import SeEncoderStage

MRI_VOLUME_METADATA: dict[str, Any] = {
  "origin": (-223.50292558502, 223.5, -123.99472688356),
  "spacing": (2.0000000005566174, 1.0, 1.0),  # (Z, Y, X) in mm - matches volume_shape order
  "direction": (
      0.9999999997216766,
      0.0,
      2.359336211343342e-05,
      0.0,
      -1.0,
      0.0,
      -2.359336211343342e-05,
      0.0,
      0.9999999997216766,
  ),
  "volume_shape": (125, 448, 448),  # (Depth, Height, Width) = (Z, Y, X)
  "label_values": (0, 1),
}


# Note: Helper functions moved to nas_helper.py


def _build_encoder_candidates() -> list[OperationChoice]:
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


def _build_decoder_fusion_candidates() -> list[OperationChoice]:
  return _build_encoder_candidates()


def _build_upsample_candidates() -> list[OperationChoice]:
  """Build all decoder upsampling candidates for NAS search."""
  return [
      # SE Decoder: Transpose + SE attention
      OperationChoice(
          name="se_decoder",
          factory=lambda in_ch, out_ch, stride, kernel_size, reduction_ratio: SeDecoderStage(
              in_ch=in_ch,
              out_ch=out_ch,
              stride=stride_to_int(stride),
              kernel_size=kernel_size,
              reduction_ratio=reduction_ratio,
          ),
          kwargs={"kernel_size": 2, "reduction_ratio": 8},
      ),
      # GELAN Decoder: Transpose + GELAN (CSP + SPP)
      OperationChoice(
          name="gelan_decoder",
          factory=lambda in_ch, out_ch, stride, kernel_size: GLENDecoderStage(
              in_ch=in_ch,
              out_ch=out_ch,
              stride=stride_to_int(stride),
              kernel_size=kernel_size,
          ),
          kwargs={"kernel_size": 2},
      ),
      # ChannelDepth Decoder: Transpose + ChannelDepth attention
      OperationChoice(
          name="channel_depth_decoder",
          factory=lambda in_ch, out_ch, stride, kernel_size, reduction_ratio: ChannelDepthDecoderStage(
              in_ch=in_ch,
              out_ch=out_ch,
              stride=stride_to_int(stride),
              kernel_size=kernel_size,
              reduction_ratio=reduction_ratio,
          ),
          kwargs={"kernel_size": 2, "reduction_ratio": 8},
      ),
  ]

class NasSearchSuperUnet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        # If not None → use anisotropic stem cells & tail balancing (your requirement)
        stem_kernel_size: _int_scale_or_tuple_3t | None = (1, 3, 3),
        stem_stride: _int_scale_or_tuple_3t = 1,         # user-chosen anisotropic stride, e.g. (1,2,2)
        stem_padding: _int_scale_or_tuple_3t = (0, 1, 1),
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        down_strides: Sequence[_int_scale_or_tuple_3t] | None = None,
        *,
        metadata: dict[str, Any] = MRI_VOLUME_METADATA,  # not used for spacing decisions anymore
    ) -> None:
        super().__init__()

        if len(encoder_channels) < 2:
            raise ValueError("Provide at least two encoder stages (including bottleneck).")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_channels = list(encoder_channels)
        self.stem_channels = self.encoder_channels[0]
        self.metadata = dict(metadata)  # kept for compatibility; not used to infer anisotropy

        # tuple helpers
        def _to3(v, default=(1, 1, 1)):
            if isinstance(v, tuple):
                return tuple(int(x) for x in v)
            return (int(v), int(v), int(v)) if isinstance(v, (int,)) else default

        # normalize stem params (when provided)
        self.stem_kernel_size = None if stem_kernel_size is None else (
            stem_kernel_size if isinstance(stem_kernel_size, tuple) else (stem_kernel_size,) * 3
        )
        self.stem_stride = _to3(stem_stride, (1, 1, 1))
        self.stem_padding = stem_padding if isinstance(stem_padding, tuple) else (stem_padding,) * 3

        # encoder/bottleneck stride schedule
        stage_count = len(self.encoder_channels) - 1
        num_strides_needed = stage_count + 1
        default_stride = (2,) * num_strides_needed
        self.down_strides = list(down_strides or default_stride)
        if len(self.down_strides) != num_strides_needed:
            raise ValueError(
                f"Expected {num_strides_needed} down strides (one per encoder stage + one for bottleneck), "
                f"received {len(self.down_strides)}."
            )

        # ----------------- STEM CELLS (as per your rule) -----------------
        if self.stem_kernel_size is not None:
            # Anisotropic encoder stem cell:
            #   Conv(k=stem_kernel_size, s=1) → Conv(k=stem_kernel_size or 1x1x1, s=stem_stride)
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
            # Avoid double downsample at first encoder only if we actually downsampled here
            if any(s > 1 for s in self.stem_stride):
                self.down_strides[0] = 1

            # Decoder stem (tail balancing): ConvT(stride=stem_stride) → Conv(k=stem_kernel_size)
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
            # Classic single-conv stem (no anisotropic equalization here)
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

        # ----------------- NAS candidates -----------------
        encoder_candidates = _build_encoder_candidates()
        decoder_candidates = _build_decoder_fusion_candidates()
        up_candidates = _build_upsample_candidates()

        # ----------------- ENCODER -----------------
        self.down_ops = nn.ModuleList()
        for idx in range(stage_count):
            in_ch = self.stem_channels if idx == 0 else self.encoder_channels[idx - 1]
            out_ch = self.encoder_channels[idx]
            self.down_ops.append(
                MixedOp(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    stride=self.down_strides[idx],  # int stride (first may be 1)
                    candidates=encoder_candidates,
                )
            )

        # ----------------- BOTTLENECK -----------------
        self.bottom_block = MixedOp(
            in_channels=self.encoder_channels[-2],
            out_channels=self.encoder_channels[-1],
            stride=self.down_strides[stage_count],
            candidates=encoder_candidates,
        )

        # ----------------- DECODER (U-Net convention) -----------------
        self.up_ops = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for idx in range(stage_count):
            enc_idx = stage_count - idx - 1
            up_in = self.encoder_channels[enc_idx + 1]
            up_out = self.encoder_channels[enc_idx]
            upsample_stride = self.down_strides[enc_idx + 1]  # mirror deeper stage
            self.up_ops.append(
                MixedOp(
                    in_channels=up_in,
                    out_channels=up_out,
                    stride=upsample_stride,
                    candidates=up_candidates,
                )
            )
            self.dec_blocks.append(
                MixedOp(
                    in_channels=up_out * 2,   # concat: up + skip
                    out_channels=up_out,
                    stride=1,
                    candidates=decoder_candidates,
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
            x = down(x, tau=tau)
            skips.append(x)

        # 3) Bottleneck
        x = self.bottom_block(x, tau=tau)

        # 4) Decoder: up-sample → align → concat skip → decoder(attention)
        for up, dec, skip in zip(self.up_ops, self.dec_blocks, reversed(skips)):
            x = up(x, tau=tau)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = dec(x, tau=tau)

        # 5) Tail balancing (decoder stem cell) if anisotropic stem used
        x = self.decoder_stem(x)

        # 6) Final safety: exact spatial restore
        if x.shape[2:] != input_spatial:
            x = F.interpolate(x, size=input_spatial, mode='trilinear', align_corners=False)

        # 7) Logits
        return self.head(x)

    def expected_flops(self, input_shape: _int_shape_5d) -> torch.Tensor:
        device = self.head.weight.device
        dtype = self.head.weight.dtype

        total = torch.zeros((), device=device, dtype=dtype)

        # ---------------- Stem FLOPs ----------------
        # Two cases: (A) anisotropic stem cells active (stem_kernel_size not None)
        #            (B) classic single-conv fallback (stem_kernel_size is None)
        if self.stem_kernel_size is not None:
            # conv1: k = stem_kernel_size, s = 1
            k1 = self.stem_kernel_size
            p1 = tuple(k // 2 for k in k1)
            stem1_shape = conv3d_output_shape(input_shape, self.stem_channels, k1, (1, 1, 1), p1)
            total = total + torch.as_tensor(
                conv3d_flops(self.in_channels, self.stem_channels, k1, stem1_shape),
                device=device, dtype=dtype
            )
            # conv2: k = stem_kernel_size (or 1x1x1 if stride-only), s = stem_stride
            k2 = (1, 1, 1) if getattr(self, "use_stride_only", False) else k1
            p2 = tuple(k // 2 for k in k2)
            stem2_shape = conv3d_output_shape(stem1_shape, self.stem_channels, k2, self.stem_stride, p2)
            total = total + torch.as_tensor(
                conv3d_flops(self.stem_channels, self.stem_channels, k2, stem2_shape),
                device=device, dtype=dtype
            )
            shape = stem2_shape
        else:
            # classic fallback stem: single conv (3,3,3), stride 1
            k = (3, 3, 3)
            p = (1, 1, 1)
            stem_shape = conv3d_output_shape(input_shape, self.stem_channels, k, (1, 1, 1), p)
            total = total + torch.as_tensor(
                conv3d_flops(self.in_channels, self.stem_channels, k, stem_shape),
                device=device, dtype=dtype
            )
            shape = stem_shape

        # ---------------- Encoder FLOPs ----------------
        skip_shapes: list[_int_shape_5d] = []
        for down in self.down_ops:
            flops, shape = down.expected_flops_and_output_shape(shape)
            total = total + flops
            skip_shapes.append(shape)

        # ---------------- Bottleneck ----------------
        flops, shape = self.bottom_block.expected_flops_and_output_shape(shape)
        total = total + flops

        # ---------------- Decoder (upsample + fuse) ----------------
        for up, dec, skip_shape in zip(self.up_ops, self.dec_blocks, reversed(skip_shapes)):
            flops, shape = up.expected_flops_and_output_shape(shape, target_shape=skip_shape[2:])
            total = total + flops
            merged = (shape[0], shape[1] + skip_shape[1], *skip_shape[2:])
            flops, shape = dec.expected_flops_and_output_shape(merged)
            total = total + flops

        # ---------------- Decoder stem (tail balancing) ----------------
        # If decoder_stem is Identity, skip; else count ConvTranspose3d + Conv3d
        if not isinstance(self.decoder_stem, nn.Identity):
            C = self.encoder_channels[0]
            # ConvTranspose3d: kernel=stride=self.stem_stride, padding=(0,0,0), output_padding=(0,0,0)
            kT = self.stem_stride
            outT = convtranspose3d_output_shape(shape, C, kT, kT, (0, 0, 0), (0, 0, 0))
            # FLOPs for ConvTranspose3d ~ same scaling as conv; use conv3d_flops with output shape 'outT'
            total = total + torch.as_tensor(
                conv3d_flops(C, C, kT, outT),
                device=device, dtype=dtype
            )
            # Follow-up Conv3d: kernel = stem_kernel_size, stride=1
            k3 = self.stem_kernel_size
            p3 = tuple(k // 2 for k in k3)
            out3 = conv3d_output_shape(outT, C, k3, (1, 1, 1), p3)
            total = total + torch.as_tensor(
                conv3d_flops(C, C, k3, out3),
                device=device, dtype=dtype
            )
            shape = out3

        # ---------------- Head ----------------
        head_out = conv3d_output_shape(shape, self.num_classes, (1, 1, 1), (1, 1, 1), (0, 0, 0))
        total = total + torch.as_tensor(
            conv3d_flops(self.encoder_channels[0], self.num_classes, (1, 1, 1), head_out),
            device=device, dtype=dtype
        )
        return total

    def trace_feature_shapes(self, input_shape: _int_shape_5d) -> dict[str, Any]:
        trace: dict[str, Any] = {
            "stem": None,
            "encoder": [],
            "bottleneck": None,
            "decoder": [],
            "pre_head": None,
            "logits": None,
        }

        # Stem shape (kernel and padding are already tuples)
        stem_kernel = self.stem_kernel_size
        stem_padding_tuple = self.stem_padding
        stem_shape = conv3d_output_shape(
            input_shape, self.stem_channels, stem_kernel, self.stem_stride, stem_padding_tuple
        )
        trace["stem"] = stem_shape

        # Encoder shapes
        shape = stem_shape
        skip_shapes: list[_int_shape_5d] = []
        for down in self.down_ops:
            _, shape = down.expected_flops_and_output_shape(shape)
            skip_shapes.append(shape)  # Collect skip shape AFTER encoder operation
            trace["encoder"].append(shape)

        # Bottleneck shape
        _, shape = self.bottom_block.expected_flops_and_output_shape(shape)
        trace["bottleneck"] = shape

        # Decoder shapes
        decoder_shapes: list[_int_shape_5d] = []
        for up, dec, skip_shape in zip(self.up_ops, self.dec_blocks, reversed(skip_shapes)):
            _, up_shape = up.expected_flops_and_output_shape(shape, target_shape=skip_shape[2:])
            merged = (up_shape[0], up_shape[1] + skip_shape[1], *skip_shape[2:])
            _, shape = dec.expected_flops_and_output_shape(merged)
            decoder_shapes.append(shape)
        trace["decoder"] = decoder_shapes

        # Apply final upsample to restore original spatial dimensions
        # Note: No final_decoder_up needed since stem_channels = encoder_channels[0]
        upsample_factor = self.down_strides[0] if isinstance(self.down_strides[0], tuple) else (self.down_strides[0],) * 3
        final_shape = (
            shape[0],
            shape[1],
            shape[2] * upsample_factor[0],
            shape[3] * upsample_factor[1],
            shape[4] * upsample_factor[2],
        )

        # Pre-head shape: decoder output only (NO stem skip concatenation)
        trace["pre_head"] = final_shape

        # Logits shape
        trace["logits"] = conv3d_output_shape(final_shape, self.num_classes, (1, 1, 1), (1, 1, 1), (0, 0, 0))

        return trace

    def calculate_flops(self, input_shape: tuple[int, int, int, int, int]) -> float:
        """
        Calculate TOTAL FLOPs of ALL operations in the supernet.

        This sums the FLOPs of all candidate operations in each MixedOp,
        representing the total computational cost of the entire search space.
        """
        # --- Stem ---
        total = 0.0
        B, C_in, D, H, W = input_shape

        if self.stem_kernel_size is not None:
            k1 = self.stem_kernel_size
            p1 = tuple(k // 2 for k in k1)
            stem1_shape = conv3d_output_shape(input_shape, self.stem_channels, k1, (1, 1, 1), p1)
            total += float(conv3d_flops(self.in_channels, self.stem_channels, k1, stem1_shape))
            k2 = (1, 1, 1) if getattr(self, "use_stride_only", False) else k1
            p2 = tuple(k // 2 for k in k2)
            shape = conv3d_output_shape(stem1_shape, self.stem_channels, k2, self.stem_stride, p2)
            total += float(conv3d_flops(self.stem_channels, self.stem_channels, k2, shape))
        else:
            k = (3, 3, 3)
            p = (1, 1, 1)
            shape = conv3d_output_shape(input_shape, self.stem_channels, k, (1, 1, 1), p)
            total += float(conv3d_flops(self.in_channels, self.stem_channels, k, shape))

        # --- Encoder ---
        for down in self.down_ops:
            flops, shape = down.calculate_total_flops(shape)
            total += flops

        # --- Bottleneck ---
        flops, shape = self.bottom_block.calculate_total_flops(shape)
        total += flops

        # --- Decoder ---
        # Collect skip shapes by recomputing encoder output shapes
        if self.stem_kernel_size is not None:
            k1 = self.stem_kernel_size
            p1 = tuple(k // 2 for k in k1)
            s1 = conv3d_output_shape(input_shape, self.stem_channels, k1, (1, 1, 1), p1)
            k2 = (1, 1, 1) if getattr(self, "use_stride_only", False) else k1
            p2 = tuple(k // 2 for k in k2)
            s = conv3d_output_shape(s1, self.stem_channels, k2, self.stem_stride, p2)
        else:
            k = (3, 3, 3)
            p = (1, 1, 1)
            s = conv3d_output_shape(input_shape, self.stem_channels, k, (1, 1, 1), p)

        skip_shapes = []
        for down in self.down_ops:
            _, s = down.calculate_total_flops(s)
            skip_shapes.append(s)

        # Decoder loops
        for up, dec, skip_shape in zip(self.up_ops, self.dec_blocks, reversed(skip_shapes)):
            flops, shape = up.calculate_total_flops(shape, target_shape=skip_shape[2:])
            total += flops
            merged = (shape[0], shape[1] + skip_shape[1], *skip_shape[2:])
            flops, shape = dec.calculate_total_flops(merged)
            total += flops

        # Decoder stem (if present)
        if not isinstance(self.decoder_stem, nn.Identity):
            C = self.encoder_channels[0]
            kT = self.stem_stride
            outT = convtranspose3d_output_shape(shape, C, kT, kT, (0, 0, 0), (0, 0, 0))
            total += float(conv3d_flops(C, C, kT, outT))
            k3 = self.stem_kernel_size
            p3 = tuple(k // 2 for k in k3)
            out3 = conv3d_output_shape(outT, C, k3, (1, 1, 1), p3)
            total += float(conv3d_flops(C, C, k3, out3))
            shape = out3

        # Head
        head_out = conv3d_output_shape(shape, self.num_classes, (1, 1, 1), (1, 1, 1), (0, 0, 0))
        total += float(conv3d_flops(self.encoder_channels[0], self.num_classes, (1, 1, 1), head_out))
        return total

    def arch_parameters(self) -> Iterable[nn.Parameter]:
        modules = (
            list(self.down_ops)
            + [self.bottom_block]
            + list(self.up_ops)
            + list(self.dec_blocks)
        )
        for module in modules:
            yield from module.arch_parameters()

    def weight_parameters(self) -> Iterable[nn.Parameter]:
        for name, param in self.named_parameters():
            if "alphas" not in name:
                yield param

    def architecture_summary(self) -> dict[str, Any]:
        """
        Summarize current architecture choices with probabilities per MixedOp.
        """
        def summarize_op(op: MixedOp) -> dict[str, Any]:
            return {
                "selected": op.get_selected_op_name(),
                "candidates": op.describe_candidates(),
            }

        encoder = [
            {
                "stage": idx,
                **summarize_op(op),
            }
            for idx, op in enumerate(self.down_ops)
        ]

        decoder = [
            {
                "stage": idx,
                **summarize_op(op),
            }
            for idx, op in enumerate(self.dec_blocks)
        ]

        upsample = [
            {
                "stage": idx,
                **summarize_op(op),
            }
            for idx, op in enumerate(self.up_ops)
        ]

        summary: dict[str, Any] = {
            "encoder": encoder,
            "bottleneck": summarize_op(self.bottom_block),
            "upsample": upsample,
            "decoder": decoder,
        }

        return summary

    def summary(self, input_shape: tuple[int, int, int, int, int] = (1, 1, 125, 448, 448), verbose: bool = True) -> dict[str, Any]:
        """
        Print architecture summary like TensorFlow's model.summary().

        Args:
            input_shape: Input tensor shape (B, C, D, H, W)
            verbose: If True, print the summary table

        Returns:
            dict: Summary statistics including total parameters, FLOPs, etc.
        """
        trace = self.trace_feature_shapes(input_shape)

        # Calculate total parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        arch_params = sum(p.numel() for p in self.arch_parameters())
        weight_params = total_params - arch_params

        # Calculate FLOPs
        try:
            total_flops = self.calculate_flops(input_shape)
            flops_str = f"{total_flops / 1e9:.2f} GFLOPs"
        except:
            total_flops = 0
            flops_str = "N/A"

        if verbose:
            print("=" * 100)
            print(f"{'NasSearchSuperUnet3D Model Summary':^100}")
            print("=" * 100)
            print(f"{'Layer (type)':<40} {'Output Shape':<30} {'Param #':>15}")
            print("=" * 100)

            # Stem
            stem_shape = trace["stem"]
            stem_params = sum(p.numel() for p in self.stem.parameters())
            print(f"{'stem (Conv3d+InstanceNorm+PReLU)':<40} {str(stem_shape):<30} {stem_params:>15,}")
            print("-" * 100)

            # Encoders
            for idx, shape in enumerate(trace["encoder"]):
                op_params = sum(p.numel() for p in self.down_ops[idx].parameters())
                print(f"{'encoder_' + str(idx) + ' (MixedOp)':<40} {str(shape):<30} {op_params:>15,}")
            print("-" * 100)

            # Bottleneck
            bottleneck_shape = trace["bottleneck"]
            bottleneck_params = sum(p.numel() for p in self.bottom_block.parameters())
            print(f"{'bottleneck (MixedOp)':<40} {str(bottleneck_shape):<30} {bottleneck_params:>15,}")
            print("-" * 100)

            # Decoders
            for idx, shape in enumerate(trace["decoder"]):
                # Upsample
                up_params = sum(p.numel() for p in self.up_ops[idx].parameters())
                print(f"{'decoder_up_' + str(idx) + ' (MixedOp)':<40} {'...':<30} {up_params:>15,}")
                # Decoder block
                dec_params = sum(p.numel() for p in self.dec_blocks[idx].parameters())
                print(f"{'decoder_block_' + str(idx) + ' (MixedOp)':<40} {str(shape):<30} {dec_params:>15,}")
            print("-" * 100)

            # Final upsample
            print(f"{'final_upsample (Upsample)':<40} {'...':<30} {0:>15,}")

            # Head
            pre_head_shape = trace["pre_head"]
            logits_shape = trace["logits"]
            head_params = sum(p.numel() for p in self.head.parameters())
            print(f"{'head (Conv3d)':<40} {str(logits_shape):<30} {head_params:>15,}")

            print("=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"Trainable params: {trainable_params:,}")
            print(f"  - Weight params: {weight_params:,}")
            print(f"  - Architecture params (alphas): {arch_params:,}")
            print(f"Non-trainable params: {total_params - trainable_params:,}")
            print(f"Computational cost: {flops_str}")
            print("=" * 100)
            print(f"Input shape: {input_shape}")
            print(f"Output shape: {logits_shape}")
            print("=" * 100)

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "weight_params": weight_params,
            "arch_params": arch_params,
            "flops": total_flops,
            "input_shape": input_shape,
            "output_shape": trace["logits"],
        }
