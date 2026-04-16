"""
Configurable skip connection fusion modules for 3D U-Net decoder.

Supports multiple strategies for combining encoder skip features with
decoder upsampled features, addressing the semantic gap between encoder
(low-level edges/textures) and decoder (high-level semantic) features.

Modes:
    - concat: Standard channel concatenation (default, backward compatible)
    - bifpn: BiFPN weighted addition with learnable importance weights
    - spatial_gate: Attention gate that spatially filters encoder features
    - add: Simple element-wise addition (no learnable params)
    - adaptive: BiFPN for early decoder (deep) + spatial gate for late decoder (shallow)

Literature:
    - BiFPN: Tan et al., EfficientDet (CVPR 2020)
    - Attention Gate: Oktay et al., Attention U-Net (MIDL 2018)
    - Adaptive strategy: BiFPN for global channel balance at deep stages,
      spatial gate for precise boundary localization at shallow stages
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D


class BiFPNWeightedAdd3D(nn.Module):
    """
    BiFPN-style weighted skip fusion (Tan et al., EfficientDet 2020).

    Combines two feature maps using learnable importance weights with
    fast normalized fusion:
        y = (w0 * x_up + w1 * x_skip) / (w0 + w1 + eps)

    ReLU ensures non-negative weights, division normalizes contributions.
    Optional anisotropic (1,3,3) refinement for MRI spacing (D=2mm, HW=1mm).

    Args:
        ch: Number of channels (must match for both inputs)
        use_refine: Enable anisotropic DWSepConv refinement after fusion
        eps: Small constant for numerical stability
    """

    def __init__(self, ch: int, use_refine: bool = True, eps: float = 1e-4):
        super().__init__()
        self.ch = ch
        self.eps = eps
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32))

        # Anisotropic refinement: (1,3,3) kernel matches MRI spacing ratio 2:1:1
        # Depth=2mm → kernel_size=1 (already at Nyquist), HW=1mm → kernel_size=3
        self.refine = (
            DepthWiseSeparableConv3D(
                in_channels=ch, out_channels=ch,
                kernel_size=(1, 3, 3), padding=(0, 1, 1),
                stride=1, linear_bottleneck=True
            )
            if use_refine else nn.Identity()
        )

    def forward(self, x_up: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        w = F.relu(self.w)
        denom = w[0] + w[1] + self.eps
        y = (w[0] * x_up + w[1] * x_skip) / denom
        return self.refine(y)

    def calculate_flops(self, input_shape):
        B, C, D, H, W = input_shape
        spatial = D * H * W
        # Weighted add: 2 multiply + 1 add + 1 divide per element
        add_flops = 4 * C * spatial
        # Refine FLOPs
        if hasattr(self.refine, 'calculate_flops'):
            refine_flops = self.refine.calculate_flops(input_shape)
        else:
            refine_flops = 0
        return add_flops + refine_flops


class AttentionGate3D(nn.Module):
    """
    Spatial attention gate for skip connections (Oktay et al., Attention U-Net 2018).

    Uses decoder features as a "query" to spatially gate encoder features.
    Produces a spatial attention map alpha in [0, 1] that highlights
    regions the decoder considers relevant.

    Flow:
        g_enc = Conv1x1(x_skip)                         # Project encoder
        g_dec = Conv1x1(x_decoder)                       # Project decoder
        alpha = Sigmoid(Conv1x1(PReLU(BN(g_enc + g_dec)))) # Attention map
        output = x_skip * alpha                          # Gated features

    Args:
        ch: Number of input channels for both skip and decoder features
        inner_ch: Bottleneck channels for attention computation (default: ch//4)
    """

    def __init__(self, ch: int, inner_ch: int | None = None):
        super().__init__()
        inner_ch = inner_ch or max(1, ch // 4)

        self.w_enc = nn.Conv3d(ch, inner_ch, kernel_size=1, bias=False)
        self.bn_enc = nn.BatchNorm3d(inner_ch)
        self.w_dec = nn.Conv3d(ch, inner_ch, kernel_size=1, bias=False)
        self.bn_dec = nn.BatchNorm3d(inner_ch)
        self.act = nn.PReLU(inner_ch)
        self.psi = nn.Conv3d(inner_ch, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_skip: torch.Tensor, x_decoder: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_skip: Encoder skip features (B, C, D, H, W)
            x_decoder: Decoder upsampled features (B, C, D, H, W)

        Returns:
            Gated skip features (B, C, D, H, W)
        """
        g_enc = self.bn_enc(self.w_enc(x_skip))
        g_dec = self.bn_dec(self.w_dec(x_decoder))
        alpha = self.sigmoid(self.psi(self.act(g_enc + g_dec)))
        return x_skip * alpha

    def calculate_flops(self, input_shape):
        B, C, D, H, W = input_shape
        inner_ch = self.w_enc.out_channels
        spatial = D * H * W
        # w_enc: C * inner_ch per spatial position
        # w_dec: C * inner_ch per spatial position
        # psi: inner_ch * 1 per spatial position
        # add + bn + act + sigmoid + multiply
        flops = (2 * C * inner_ch * spatial +
                 inner_ch * spatial +       # bn + act
                 inner_ch * spatial +       # psi
                 C * spatial)               # sigmoid + multiply
        return flops


class SkipFusion3D(nn.Module):
    """
    Single-stage skip fusion module replacing torch.cat([x_up, skip], dim=1).

    Output has the SAME number of channels as input (ch), NOT doubled.
    This is key: non-concat fusion keeps channel count at C, halving decoder FLOPs.

    Args:
        ch: Number of channels (both x_up and x_skip must have this)
        mode: 'bifpn', 'spatial_gate', or 'add'
        use_refine: Enable anisotropic refinement convolution
    """

    def __init__(self, ch: int, mode: str = 'bifpn', use_refine: bool = True):
        super().__init__()
        self.ch = ch
        self.mode = mode

        if mode == 'bifpn':
            self.fusion = BiFPNWeightedAdd3D(ch=ch, use_refine=use_refine)
        elif mode == 'spatial_gate':
            self.gate = AttentionGate3D(ch=ch)
            self.refine = (
                DepthWiseSeparableConv3D(
                    in_channels=ch, out_channels=ch,
                    kernel_size=(1, 3, 3), padding=(0, 1, 1),
                    stride=1, linear_bottleneck=True
                )
                if use_refine else nn.Identity()
            )
        elif mode == 'add':
            pass  # Simple addition, no learnable params
        else:
            raise ValueError(f"Unknown skip fusion mode: {mode}")

    def forward(self, x_up: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        """
        Fuse upsampled decoder features with encoder skip features.

        Args:
            x_up: Decoder upsampled features (B, C, D, H, W)
            x_skip: Encoder skip features (B, C, D, H, W)

        Returns:
            Fused features (B, C, D, H, W) — same channels as input
        """
        if self.mode == 'bifpn':
            return self.fusion(x_up, x_skip)
        elif self.mode == 'spatial_gate':
            gated_skip = self.gate(x_skip, x_up)
            out = x_up + gated_skip
            return self.refine(out)
        else:  # add
            return x_up + x_skip

    def calculate_flops(self, input_shape):
        B, C, D, H, W = input_shape
        spatial = D * H * W
        if self.mode == 'bifpn':
            return self.fusion.calculate_flops(input_shape)
        elif self.mode == 'spatial_gate':
            gate_flops = self.gate.calculate_flops(input_shape)
            add_flops = C * spatial
            if hasattr(self.refine, 'calculate_flops'):
                refine_flops = self.refine.calculate_flops(input_shape)
            else:
                refine_flops = 0
            return gate_flops + add_flops + refine_flops
        else:  # add
            return C * spatial


def build_skip_fusion_modules(
    skip_mode: str,
    encoder_channels: list[int],
    num_stages: int,
    use_refine: bool = True,
) -> nn.ModuleList | None:
    """
    Build skip fusion modules for all decoder stages.

    Args:
        skip_mode: 'concat', 'bifpn', 'spatial_gate', 'add', or 'adaptive'
        encoder_channels: Channel counts per encoder stage (excluding bottleneck)
        num_stages: Number of decoder stages
        use_refine: Enable anisotropic refinement convolution

    Returns:
        ModuleList of SkipFusion3D modules, or None if skip_mode='concat'

    The 'adaptive' mode assigns:
        - Early decoder stages (deep, small spatial, high channels) → BiFPN
          Rationale: Global channel importance weighting is more useful when
          spatial resolution is low and channel count is high
        - Late decoder stages (shallow, large spatial, low channels) → spatial_gate
          Rationale: Precise boundary localization matters at high resolution
          where spatial attention can selectively gate fine-grained encoder features
    """
    if skip_mode == 'concat':
        return None

    modules = nn.ModuleList()
    for idx in range(num_stages):
        # Decoder reverses encoder: idx=0 is deepest, idx=num_stages-1 is shallowest
        enc_idx = num_stages - idx - 1
        ch = encoder_channels[enc_idx]

        if skip_mode in ('fusion', 'adaptive'):
            midpoint = num_stages // 2
            mode = 'bifpn' if idx < midpoint else 'spatial_gate'
        else:
            mode = skip_mode

        modules.append(SkipFusion3D(ch=ch, mode=mode, use_refine=use_refine))

    return modules
