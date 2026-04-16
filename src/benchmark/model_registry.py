"""
Benchmark Model Registry.

Registers and builds all SOTA models + our proposed model for fair comparison.

Supported models:
    "monai_unet"      - MONAI BasicUNet        (standard 3D U-Net baseline)
    "attention_unet"  - MONAI AttentionUnet     (spatial attention gates)
    "unet_plusplus"   - MONAI BasicUNetPlusPlus (dense nested skip connections)
    "segresnet"       - MONAI SegResNet         (residual encoder-decoder, MSD winner)
    "dynunet"         - MONAI DynUNet           (nnUNet-style, dynamic kernels)
    "unetr"           - MONAI UNETR             (pure ViT transformer)
    "swinunetr"       - MONAI SwinUNETR         (Swin Transformer)
    "se_with_res"     - SEUNetWithRes3D         (Proposed - Ours)
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

# ─── Path setup ─────────────────────────────────────────────────────────────
_src = Path(__file__).resolve().parent.parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# ─── MONAI models ────────────────────────────────────────────────────────────
from monai.networks.nets import (
    BasicUNet, AttentionUnet, BasicUNetPlusPlus,
    SegResNet, DynUNet, UNETR, SwinUNETR,
)

# ─── Our proposed model ──────────────────────────────────────────────────────
from model.se_unet_with_res import SEUNetWithRes


# ─── Registry metadata ────────────────────────────────────────────────────────

REGISTERED_MODELS = [
    "monai_unet",
    "attention_unet",
    "unet_plusplus",
    "segresnet",
    "dynunet",
    "unetr",
    "swinunetr",
    "se_with_res",
]

DISPLAY_NAMES = {
    "monai_unet":      "3D U-Net",
    "attention_unet":  "Attention U-Net",
    "unet_plusplus":   "UNet++ (3D)",
    "segresnet":       "SegResNet",
    "dynunet":         "DynUNet (nnUNet-style)",
    "unetr":           "UNETR",
    "swinunetr":       "SwinUNETR",
    "se_with_res":     "SEUNetWithRes3D (Ours)",
}


# ─── Factory ─────────────────────────────────────────────────────────────────

def build_model(
    name: str,
    in_channels: int,
    num_classes: int,
    patch_size: tuple,
) -> nn.Module:
    """
    Build a benchmark model.

    Args:
        name:         Model key from REGISTERED_MODELS.
        in_channels:  Input channels (1 for grayscale MRI).
        num_classes:  Output classes.
        patch_size:   (D, H, W) used as img_size for transformer models.
                      Must match roi_size used in sliding window inference.

    Returns:
        nn.Module — NOT moved to device yet.
    """
    if name not in REGISTERED_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Choose from: {REGISTERED_MODELS}"
        )

    D, H, W = patch_size

    if name == "monai_unet":
        return BasicUNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            features=(32, 32, 64, 128, 256, 32),
            act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
            norm=("instance", {"affine": True}),
            dropout=0.0,
        )

    if name == "attention_unet":
        return AttentionUnet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            channels=(32, 64, 128, 256, 320),
            strides=(2, 2, 2, 2),
            dropout=0.0,
        )

    if name == "unet_plusplus":
        # MONAI official BasicUNetPlusPlus.
        # features = (f0, f1, f2, f3, f4, out_features) — 6 values.
        # Encoder stages (f0–f4): 32→64→128→256→320 matches attention_unet,
        # dynunet, se_with_res for fair comparison.
        # out_features (last): post-upsampling head channels, kept at 32.
        return BasicUNetPlusPlus(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            features=(32, 64, 128, 256, 320, 32),
            deep_supervision=False,
            act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
            norm=("instance", {"affine": True}),
            dropout=0.0,
        )

    if name == "segresnet":
        # Residual encoder-decoder — winner of Medical Segmentation Decathlon.
        # init_filters doubles at each level: 32→64→128→256 (standard config).
        # InstanceNorm instead of default GroupNorm: GroupNorm is unstable under
        # AMP (fp16 overflow → near-zero std → NaN at bottleneck).
        return SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            init_filters=32,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            dropout_prob=0.0,
            norm=("instance", {"affine": True}),
        )

    if name == "dynunet":
        # nnUNet-style dynamic kernel architecture.
        # Strides: no downsample at stage 0, stride-2 for stages 1-4.
        # Kernel sizes follow nnUNet anisotropy-aware selection (3×3×3 isotropic).
        strides          = [(1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)]
        kernel_size      = [(3, 3, 3)] * len(strides)
        upsample_kernels = [(2, 2, 2)] * (len(strides) - 1)
        return DynUNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            kernel_size=kernel_size,
            strides=strides,
            upsample_kernel_size=upsample_kernels,
            filters=(32, 64, 128, 256, 320),
            norm_name=("INSTANCE", {"affine": True}),
            act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
            deep_supervision=False,
            res_block=True,
        )

    if name == "unetr":
        # img_size must match roi_size used in sliding window inference
        return UNETR(
            in_channels=in_channels,
            out_channels=num_classes,
            img_size=(D, H, W),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            proj_type="perceptron",
            norm_name="instance",
            res_block=True,
            dropout_rate=0.0,
        )

    if name == "swinunetr":
        # img_size was removed in newer MONAI; SwinUNETR now accepts any spatial
        # size dynamically at forward time (patch dims must still be divisible by 32)
        return SwinUNETR(
            in_channels=in_channels,
            out_channels=num_classes,
            feature_size=24,
            use_checkpoint=True,   # gradient checkpointing → saves GPU memory
        )

    if name == "se_with_res":
        return SEUNetWithRes(
            in_channels=in_channels,
            num_classes=num_classes,
            encoder_channels=(32, 64, 128, 256, 320),
            norm_type="instance",
            skip_mode="fusion",
            num_res_blocks=3,
        )
    return None
