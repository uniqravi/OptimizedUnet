"""
NAS Training V2 for Pancreas Organ Segmentation (Simplified Search Space).

This script uses NasSearchSuperUnetV2 with:
- Fixed depthwise separable upsampling (not searched)
- MixedOp fusion blocks only (searched)
- 7 MixedOps total (vs 10 in V1)
- 27x smaller search space for reduced overfitting

Benefits:
- Less overfitting on limited validation data
- Faster architecture convergence
- More stable training
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from torch.utils.data import DataLoader

# MONAI imports
from monai.data import CacheDataset, list_data_collate

from nas_training import NASConfig
from nas_training import NASTrainerV2  # New trainer for V2
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)

TARGET_SPACING = (1.0, 1.0, 2.0)


def get_data_dicts(data_dir: Path):
    """Get data dictionaries for PANTHER dataset."""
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
                "label": str(label_path),
            })

    return data_dicts


def main():
    """Main training function using V2 architecture."""
    print("\n" + "="*80)
    print(" NAS TRAINING V2 - SIMPLIFIED SEARCH SPACE")
    print("="*80)
    print("\nV2 Changes:")
    print("  - Decoder upsampling: Fixed DepthwiseSeparableTransposeConv3d")
    print("  - Total MixedOps: 7 (was 10 in V1)")
    print("  - Search space: 2,187 architectures (was 59,049 in V1)")
    print("  - Expected benefits: Less overfitting, faster convergence")
    print("="*80 + "\n")

    # Configuration (same as V1)
    config = NASConfig(
        # Model
        in_channels=1,
        num_classes=2,
        encoder_channels=(64, 128, 256, 512),

        # Training
        num_epochs=100,
        batch_size=1,
        num_samples=6,

        # Architecture search
        arch_lr=1e-3,
        tau_init=10.0,
        tau_min=1.0,
        tau_decay=0.98,
        freeze_alpha_epochs=10,
        lambda_flops=0.01,
        lambda_flops_warmup_epochs=5,

        # Weight optimization (AdamW)
        weight_optimizer="adamw",
        weight_lr=1e-3,
        weight_weight_decay=1e-4,
        weight_lr_scheduler="cosine",
        weight_warmup_epochs=5,

        # Loss (70% Dice, 30% CE, class weights [0.1, 0.9])
        loss_type="hybrid",
        loss_dice_weight=0.7,
        loss_ce_weight=0.3,
        class_weights=[0.1, 0.9],

        # Data
        patch_size=(64, 96, 96),
        val_patch_size=(64, 96, 96),
        train_val_split=0.8,
        use_augmentation=True,

        # Validation
        use_sliding_window_val=True,
        sw_batch_size=4,
        sw_overlap=0.5,

        # Logging
        log_dir="./experiments",
        experiment_name="nas_search_v2",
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
        label=2,
    )

    # Validation: patches for architecture update
    val_patch_transforms = get_complete_validation_transformations(
        patch_size=config.val_patch_size,
        target_spacing=TARGET_SPACING,
        label=2,
        enable_crop=True,
        num_sample=config.num_samples,
    )

    # Validation: full volumes for metrics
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

    # Create trainer (will use V2 architecture)
    print("="*80)
    print(" CREATING TRAINER (V2)")
    print("="*80 + "\n")

    trainer = NASTrainerV2(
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
    print(" TRAINING COMPLETE")
    print("="*80)
    print(f"\nBest Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"Checkpoints saved to: {config.get_checkpoint_dir()}")
    print(f"Logs saved to: {config.get_experiment_dir()}")
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
