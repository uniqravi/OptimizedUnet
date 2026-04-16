"""
Phase 2: Lesion Detection Training with Teacher Forcing.

Train lesion detection model on organ ROI crops with gradual
transition from GT to predicted organ masks.

Prerequisites:
- Phase 1 organ model trained (Dice ≥ 0.85)
- Organ model checkpoint path
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

from training.organ_lesion_training import LesionROITrainer
from training.organ_lesion_training.build_lesion_loaders import build_lesion_roi_loaders
from training.unet_training.config import UNetTrainingConfig
from model.nas_discovered_unet import NASDiscoveredUNet
from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet

TARGET_SPACING = (1.0, 1.0, 2.0)  # Target voxel spacing (Z, Y, X) in mm


def get_data_dicts(data_dir: Path):
    """
    Get data dictionaries for pancreas + lesion dataset.

    Returns:
        List of dicts with keys:
        - "image": Path to image
        - "organ_label": Path to organ (pancreas) segmentation
        - "lesion_label": Path to lesion segmentation
    """
    image_dir = data_dir / "ImagesTr"
    organ_label_dir = data_dir / "LabelsTr"  # Pancreas labels
    lesion_label_dir = data_dir / "LesionLabelsTr"  # Lesion labels (if separate)

    image_files = sorted(image_dir.glob("*_0000.mha"))

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        organ_label_path = organ_label_dir / f"{patient_id}.mha"
        lesion_label_path = lesion_label_dir / f"{patient_id}.mha"

        # If lesions are in same file as organ, adjust accordingly
        if organ_label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "organ_label": str(organ_label_path),
                "lesion_label": str(lesion_label_path if lesion_label_path.exists() else organ_label_path),
                # Add flag if we know which samples have lesions
                # "has_lesion": True/False,
            })

    return data_dicts


def main():
    """Main training function for Phase 2."""
    print("\n" + "="*80)
    print(" PHASE 2: LESION ROI DETECTION WITH TEACHER FORCING")
    print("="*80)
    print("\nObjective: Train lesion model on organ ROI crops")
    print("Method: Teacher forcing - gradual GT → predicted ROI transition")
    print("="*80)

    # Configuration
    config = UNetTrainingConfig(
        # Model selection
        model_type="nas_discovered",  # Should match organ model

        # Model architecture
        in_channels=1,
        num_classes=2,  # Background + lesion
        encoder_channels=(64, 128, 256, 512),
        norm_type="batch",

        # Training
        num_epochs=200,
        batch_size=2,
        num_samples=6,

        # Optimizer (AdamW)
        optimizer="adamw",
        learning_rate=1e-3,
        weight_decay=1e-4,
        betas=(0.9, 0.999),

        # LR Scheduler
        lr_scheduler="cosine",
        warmup_epochs=5,
        min_lr=1e-6,

        # Loss (70% Dice, 30% CE, class weights [0.1, 0.9])
        loss_type="hybrid",
        loss_dice_weight=0.7,
        loss_ce_weight=0.3,
        loss_dice_smooth=1e-3,
        class_weights=[0.1, 0.9],  # Background, lesion
        loss_ignore_background=True,

        # ROI Configuration
        # Expert recommendation: Balanced preset (tight margin, better coverage)
        roi_margin=(4, 12, 12),  # Margin in (Z, H, W) voxels = (8, 12, 12) mm
        min_roi_size=(40, 96, 96),  # Minimum ROI size (covers 75% of organs)

        # Teacher Forcing Schedule
        teacher_forcing_mode="step",  # "linear", "step", "exponential"
        teacher_forcing_start_ratio=1.0,  # 100% GT at start
        teacher_forcing_mid_ratio=0.5,    # 50% GT at middle
        teacher_forcing_end_ratio=0.2,    # 20% GT at end

        # Positive Sampling (for rare lesions)
        pos_sample_ratio=6.0,  # pos:neg = 6:1
        force_positive_sampling=True,

        # Data (Phase 2 - Lesion Detection)
        # Expert recommendation: Balanced preset (lesion-optimized)
        patch_size=(48, 112, 112),
        val_patch_size=(48, 112, 112),
        train_val_split=0.8,
        use_augmentation=True,

        # Validation
        use_sliding_window_val=True,
        sw_batch_size=4,
        sw_overlap=0.5,

        # Organ Model (Phase 1 checkpoint)
        organ_model_checkpoint="./experiments/phase1_organ_detection/nas_discovered_organ_unet/checkpoints/best.pth",
        organ_confidence_threshold=0.5,

        # Logging
        log_dir="./experiments",
        experiment_name="phase2_lesion_roi_detection",
        log_interval=10,
        val_interval=1,
        save_interval=10,

        # Hardware
        device="cuda",
        use_amp=True,
        seed=42,
    )

    # Print configuration
    config.print_summary()

    # Load organ model using LesionROITrainer's static method
    organ_model = LesionROITrainer.load_organ_model(
        checkpoint_path=Path(config.organ_model_checkpoint),
        model_type=config.model_type,
        in_channels=config.in_channels,
        encoder_channels=config.encoder_channels,
        norm_type=config.norm_type,
        device=config.device,
    )

    # Data directory
    data_dir = Path("/Users/ravi/Downloads/PANTHER_Task2")
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}\n"
            "Please update data_dir in script."
        )

    print("\n" + "="*80)
    print(" PREPARING DATA")
    print("="*80)

    # Get data dictionaries
    data_dicts = get_data_dicts(data_dir)
    print(f"\nTotal cases: {len(data_dicts)}")

    # Split train/val
    split_idx = int(len(data_dicts) * config.train_val_split)
    train_dicts = data_dicts[:split_idx]
    val_dicts = data_dicts[split_idx:]

    print(f"Training cases: {len(train_dicts)}")
    print(f"Validation cases: {len(val_dicts)}")

    print("\nCreating MONAI-style lesion ROI pipeline...")
    print("Stage 1: Full volume loading & geometry standardization (cached)")
    print("Stage 2: Teacher forcing + ROI extraction + patch sampling (per-iteration)")

    # Create data loaders with new MONAI pipeline
    train_loader, val_loader_full = build_lesion_roi_loaders(
        train_files=train_dicts,
        val_files=val_dicts,
        organ_model=organ_model,
        batch_size=config.batch_size,
        num_workers=0,  # Set to 0 to avoid CUDA-in-fork issues
        pixdim=TARGET_SPACING,
        patch_size=config.patch_size,
        train_num_samples=config.num_samples,
        val_num_samples=config.num_samples,
        teacher_forcing_ratio_train=config.teacher_forcing_start_ratio,
        teacher_forcing_ratio_val=config.teacher_forcing_start_ratio,
        roi_margin=config.roi_margin,
        min_roi_size=config.min_roi_size,
        device=config.device,
        use_aug=config.use_augmentation,
        cache_rate=0.2,  # Cache 20% of data
    )

    # For compatibility with trainer, create val_loader_patches (same as val_loader_full)
    val_loader_patches = val_loader_full

    print("✓ Data preparation complete")
    print(f"  Train loader: {len(train_loader)} batches")
    print(f"  Val loader: {len(val_loader_full)} batches\n")

    # Create trainer
    print("="*80)
    print(" CREATING LESION ROI TRAINER")
    print("="*80 + "\n")

    trainer = LesionROITrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader_full,
        val_loader_patches=val_loader_patches,
    )

    # Train
    print("\n" + "="*80)
    print(" STARTING TRAINING")
    print("="*80)
    print("\nTeacher Forcing Schedule:")
    print(f"  Epochs 0-{config.num_epochs//3}: 100% GT ROIs")
    print(f"  Epochs {config.num_epochs//3}-{2*config.num_epochs//3}: 50% GT ROIs")
    print(f"  Epochs {2*config.num_epochs//3}-{config.num_epochs}: 20% GT ROIs")
    print("="*80 + "\n")

    trainer.train()

    print("\n" + "="*80)
    print(" PHASE 2 TRAINING COMPLETE")
    print("="*80)
    print(f"\nLesion Model Performance:")
    print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"\nInference Pipeline:")
    print(f"  1. Use organ model to detect ROI")
    print(f"  2. Extract ROI with margin {config.roi_margin}")
    print(f"  3. Use lesion model on ROI")
    print(f"  4. Map predictions back to full volume")
    print(f"\nModels saved:")
    print(f"  Organ: {config.organ_model_checkpoint}")
    print(f"  Lesion: {config.get_checkpoint_dir() / 'best.pth'}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
