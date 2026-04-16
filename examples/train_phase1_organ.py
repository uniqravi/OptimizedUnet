"""
Phase 1: Organ Detection Training.

Train organ segmentation model (e.g., pancreas) to Dice ≥ 0.85.
This provides reliable ROI proposals for Phase 2 lesion detection.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from torch.utils.data import DataLoader

# MONAI imports
from monai.data import CacheDataset, list_data_collate

from training.organ_lesion_training import OrganTrainer
from training.unet_training.config import UNetTrainingConfig
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)

TARGET_SPACING = (1.0, 1.0, 2.0)


def get_data_dicts(data_dir: Path):
    """
    Get data dictionaries for pancreas dataset.

    Returns:
        List of dicts with keys: "image", "label" (organ segmentation)
    """
    image_dir = data_dir / "ImagesTr"
    label_dir = data_dir / "LabelsTr"

    image_files = sorted(image_dir.glob("*_0000.mha"))

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"

        if label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),  # Organ segmentation
            })

    return data_dicts


def main():
    """Main training function for Phase 1."""
    print("\n" + "="*80)
    print(" PHASE 1: ORGAN DETECTION TRAINING")
    print("="*80)
    print("\nObjective: Train organ model (pancreas) to Dice ≥ 0.85")
    print("Output: Trained organ model for Phase 2 ROI extraction")
    print("="*80)

    # Configuration
    config = UNetTrainingConfig(
        # Model selection
        model_type="nas_discovered",  # "se", "gelan", "channel_depth", "nas_discovered"

        # Model architecture
        in_channels=1,
        num_classes=2,  # Background + organ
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
        class_weights=[0.1, 0.9],  # Background, organ
        loss_ignore_background=True,

        # Data (Phase 1 - Organ Detection)
        # Expert recommendation: Balanced preset (95th percentile, GPU-optimized)
        patch_size=(64, 128, 192),
        val_patch_size=(64, 128, 192),
        train_val_split=0.8,
        use_augmentation=True,

        # Validation
        use_sliding_window_val=True,
        sw_batch_size=4,
        sw_overlap=0.5,

        # Logging
        log_dir="./experiments",
        experiment_name="phase1_organ_detection",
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

    # Transformations
    train_transforms = get_complete_training_transformations(
        patch_size=config.patch_size,
        target_spacing=TARGET_SPACING,
        num_sample=config.num_samples,
        label=2,  # Organ label
    )

    # Validation: patches for faster validation
    val_patch_transforms = get_complete_validation_transformations(
        patch_size=config.val_patch_size,
        target_spacing=TARGET_SPACING,
        label=2,
        enable_crop=True,
        num_sample=config.num_samples,
    )

    # Validation: full volumes for accurate metrics
    val_full_transforms = get_complete_validation_transformations(
        patch_size=config.val_patch_size,
        target_spacing=TARGET_SPACING,
        label=2,
        enable_crop=False,
    )

    # Create datasets
    print("\nCreating datasets (CacheDataset for speed)...")
    train_ds = CacheDataset(
        data=train_dicts,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    val_ds_patches = CacheDataset(
        data=val_dicts,
        transform=val_patch_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    val_ds_full = CacheDataset(
        data=val_dicts,
        transform=val_full_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    # Create data loaders
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 after caching
        collate_fn=list_data_collate,
        pin_memory=config.pin_memory,
    )

    val_loader_patches = DataLoader(
        val_ds_patches,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=list_data_collate,
        pin_memory=config.pin_memory,
    )

    val_loader_full = DataLoader(
        val_ds_full,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=list_data_collate,
        pin_memory=config.pin_memory,
    )

    print("✓ Data preparation complete\n")

    # Create trainer
    print("="*80)
    print(" CREATING ORGAN TRAINER")
    print("="*80 + "\n")

    trainer = OrganTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader_full,
        val_loader_patches=val_loader_patches,
    )

    # Train
    print("\n" + "="*80)
    print(" STARTING TRAINING")
    print("="*80 + "\n")

    trainer.train()

    print("\n" + "="*80)
    print(" PHASE 1 TRAINING COMPLETE")
    print("="*80)
    print(f"\nOrgan Model Performance:")
    print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"  Target: Dice ≥ 0.85 for Phase 2")
    if trainer.best_metric >= 0.85:
        print(f"  ✓ Target achieved! Ready for Phase 2")
    else:
        print(f"  ⚠ Below target. Consider training longer or tuning hyperparameters")
    print(f"\nModel saved to: {config.get_checkpoint_dir() / 'best.pth'}")
    print(f"Use this checkpoint for Phase 2 lesion detection")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
