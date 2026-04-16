"""
Phase 1: Organ Detection Trainer.

Standard U-Net training for organ segmentation (e.g., pancreas).
Supports both standard training and deep supervision training.
Target: Dice ≥ 0.85 for reliable ROI proposals in Phase 2.
"""

import torch
import torch.nn as nn

from training.unet_training.trainer import UNetTrainer
from training.unet_training.config import UNetTrainingConfig
from training.supervision_training.deep_supervision_trainer import DeepSupervisionTrainer
from model.unet_deep_supervision import UNetDeepSupervisionModel


def create_organ_trainer(
    config: UNetTrainingConfig,
    train_loader,
    val_loader,
    val_loader_patches=None,
    device=None,
):
    """
    Factory function to create appropriate trainer based on config.

    Args:
        config: UNetTrainingConfig with use_deep_supervision flag
        train_loader: Training data loader
        val_loader: Validation data loader (full volumes)
        val_loader_patches: Validation data loader (patches, optional)
        device: Device to train on

    Returns:
        OrganTrainer (standard) or OrganDeepSupervisionTrainer (with aux heads)
    """
    if config.use_deep_supervision:
        return OrganDeepSupervisionTrainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device=device,
        )
    else:
        return OrganTrainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device=device,
        )


class OrganTrainer(UNetTrainer):
    """
    Phase 1: Organ Detection Trainer (Standard).

    Trains organ segmentation model (e.g., pancreas) to high accuracy.
    Uses standard U-Net training without deep supervision.

    Target Dice: ≥ 0.85 for good ROI proposals in Phase 2.
    """

    def __init__(
        self,
        config: UNetTrainingConfig,
        train_loader,
        val_loader,
        val_loader_patches=None,
        device=None,
    ):
        """
        Initialize organ trainer.

        Args:
            config: UNetTrainingConfig instance
            train_loader: Training data loader
            val_loader: Validation data loader (full volumes)
            val_loader_patches: Validation data loader (patches, optional)
            device: Device to train on
        """
        # Call parent UNetTrainer with organ config
        super().__init__(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device=device,
        )

        print("\n" + "="*80)
        print(" PHASE 1: ORGAN DETECTION TRAINING")
        print("="*80)
        print(f"\nTarget: Train {config.model_type.upper()}-UNet for organ segmentation")
        print(f"Goal: Achieve Dice ≥ 0.85 for reliable ROI proposals")
        print(f"Output: Trained organ model for Phase 2 lesion detection")
        print("="*80 + "\n")


class OrganDeepSupervisionTrainer(DeepSupervisionTrainer):
    """
    Phase 1: Organ Detection Trainer with Deep Supervision.

    Extends the model with auxiliary heads at intermediate decoder stages.
    Use this when standard training plateaus to improve gradient flow.

    Target Dice: ≥ 0.85 for good ROI proposals in Phase 2.
    """

    def __init__(
        self,
        config: UNetTrainingConfig,
        train_loader,
        val_loader,
        val_loader_patches=None,
        device=None,
    ):
        """
        Initialize organ trainer with deep supervision.

        Args:
            config: UNetTrainingConfig with deep supervision enabled
            train_loader: Training data loader
            val_loader: Validation data loader (full volumes)
            val_loader_patches: Validation data loader (patches, optional)
            device: Device to train on
        """
        device = device or torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

        # Build deep supervision model
        model = self._build_deep_supervision_model(config, device)

        # Call parent DeepSupervisionTrainer
        # (logger will be created by UNetTrainer parent class)
        super().__init__(
            config=config,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device=device,
            aux_loss_weights=config.aux_loss_weights,
        )

        print("\n" + "="*80)
        print(" PHASE 1: ORGAN DETECTION TRAINING (DEEP SUPERVISION)")
        print("="*80)
        print(f"\nTarget: Train {config.model_type.upper()}-UNet with auxiliary heads")
        print(f"Goal: Achieve Dice ≥ 0.85 via improved gradient flow")
        print(f"Auxiliary heads: {len(config.decoder_channels)}")

        # Print auxiliary head configuration
        if config.decoder_stage_names:
            # With explicit stage names
            for i, (stage, channels) in enumerate(zip(config.decoder_stage_names, config.decoder_channels)):
                print(f"  {i+1}. {stage}: {channels} → {config.num_classes} channels")
        else:
            # Auto-detected by output channels
            for i, channels in enumerate(config.decoder_channels):
                print(f"  {i+1}. Decoder stage (out_ch={channels}): {channels} → {config.num_classes} channels")

        print(f"Output: Trained organ model for Phase 2 lesion detection")
        print("="*80 + "\n")

    def _build_deep_supervision_model(
        self,
        config: UNetTrainingConfig,
        device: torch.device
    ) -> UNetDeepSupervisionModel:
        """Build U-Net model with deep supervision and load pretrained weights if specified."""
        from model.nas_discovered_unet import NASDiscoveredUNet
        from model.se_unet import SEUNet
        from model.gelan_unet import GELANUNet
        from model.channel_depth_unet import ChannelDepthUNet
        from model.se_unet_with_res import SEUNetWithRes
        from model.gelan_unet_with_res import GELANUNetWithRes
        from model.channel_depth_unet_with_res import ChannelDepthUNetWithRes
        from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes
        from model.resnet_unet import ResNetUNet
        from model.mobilenetv3_unet import (
            mobilenetv3_unet_small,
            mobilenetv3_unet_large,
            mobilenetv3_unet_xlarge
        )

        # Build base model
        model_kwargs = {
            "in_channels": config.in_channels,
            "num_classes": config.num_classes,
            "encoder_channels": tuple(config.encoder_channels),
            "norm_type": config.norm_type,
        }

        skip_mode = config.skip_mode

        # V1 models (base, 1 conv layer per stage)
        if config.model_type == "se":
            base_model = SEUNet(**model_kwargs, skip_mode=skip_mode)
        elif config.model_type == "gelan":
            base_model = GELANUNet(**model_kwargs)
        elif config.model_type == "channel_depth":
            base_model = ChannelDepthUNet(**model_kwargs)
        elif config.model_type == "nas_discovered":
            base_model = NASDiscoveredUNet(**model_kwargs)

        # V2 models with residual blocks (configurable depth)
        elif config.model_type == "se_with_res":
            base_model = SEUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks, skip_mode=skip_mode)
        elif config.model_type == "gelan_with_res":
            base_model = GELANUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks, skip_mode=skip_mode)
        elif config.model_type == "channel_depth_with_res":
            base_model = ChannelDepthUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks, skip_mode=skip_mode)
        elif config.model_type == "nas_discovered_with_res":
            base_model = NASDiscoveredUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks, skip_mode=skip_mode)

        # Pure ResNet baseline
        elif config.model_type == "resnet":
            base_model = ResNetUNet(**model_kwargs, num_res_blocks=config.num_res_blocks)

        # MobileNetV3-UNet variants (efficient, mobile-friendly)
        elif config.model_type == "mobilenetv3_unet_small":
            base_model = mobilenetv3_unet_small(num_classes=config.num_classes)
        elif config.model_type == "mobilenetv3_unet_large":
            base_model = mobilenetv3_unet_large(num_classes=config.num_classes)
        elif config.model_type == "mobilenetv3_unet_xlarge":
            base_model = mobilenetv3_unet_xlarge(num_classes=config.num_classes)

        else:
            raise ValueError(f"Unknown model type: {config.model_type}")

        # Wrap with deep supervision
        ds_model = UNetDeepSupervisionModel(
            base_model=base_model,
            num_classes=config.num_classes,
            decoder_channels=config.decoder_channels,
            decoder_stage_names=config.decoder_stage_names,
        )

        # Load pretrained weights if specified
        if config.pretrained_checkpoint:
            ds_model.load_checkpoint(
                checkpoint_path=config.pretrained_checkpoint,
                verbose=True,
            )

        ds_model = ds_model.to(device)
        return ds_model
