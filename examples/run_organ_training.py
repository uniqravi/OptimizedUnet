#!/usr/bin/env python
"""
Phase 1: Organ Detection Training Script. for Panther Task2

Usage:
    # With YAML config and data directory
    python examples/run_organ_training.py --config configs/organ_config.yaml --data_dir /path/to/data

    # With separate image and label directories (overrides data_dir)
    python examples/run_organ_training.py \
        --config configs/organ_config.yaml \
        --image_dir /path/to/ImagesTr \
        --label_dir /path/to/LabelsTr

    # With command-line overrides
    python examples/run_organ_training.py \
        --config configs/organ_config.yaml \
        --epochs 100 \
        --batch_size 2 \
        --patch_size 64 128 128

    # Without YAML (all parameters from command-line)
    python examples/run_organ_training.py \
        --data_dir /path/to/data \
        --log_dir ./experiments \
        --epochs 200 \
        --batch_size 2

    # Default (uses default data directory if no paths specified)
    python examples/run_organ_training.py --config configs/organ_config.yaml
"""

import sys
from pathlib import Path

# Add src to path - works for both local and Colab environments
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
src_dir = project_root / "src"

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Verify path was added correctly
if not src_dir.exists():
    raise RuntimeError(
        f"Source directory not found: {src_dir}\n"
        f"Script location: {script_dir}\n"
        f"Project root: {project_root}\n"
        "Please run this script from the examples/ directory or adjust paths."
    )

from torch.utils.data import DataLoader
from monai.data import CacheDataset, list_data_collate

from training.config_utils import create_config_parser, load_config_from_args
from training.organ_lesion_training.organ_trainer import create_organ_trainer
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)

TARGET_SPACING = (1.0, 1.0, 2.0)


def get_data_dicts(data_dir: Path = None, image_dir: Path = None, label_dir: Path = None):
    """
    Get data dictionaries for pancreas dataset.

    Args:
        data_dir: Root data directory (contains ImagesTr/ and LabelsTr/)
        image_dir: Direct path to image directory (overrides data_dir)
        label_dir: Direct path to label directory (overrides data_dir)

    Returns:
        List of data dictionaries with 'image' and 'label' paths
    """
    # Priority: image_dir/label_dir > data_dir
    if image_dir and label_dir:
        print(f"\n✓ Using direct image and label directories:")
        print(f"  Images: {image_dir}")
        print(f"  Labels: {label_dir}")
    else:
        if not data_dir:
            raise ValueError("Either data_dir or both image_dir and label_dir must be provided")
        image_dir = data_dir / "ImagesTr"
        label_dir = data_dir / "LabelsTr"
        print(f"\n✓ Using data directory structure:")
        print(f"  Data dir: {data_dir}")
        print(f"  Images: {image_dir}")
        print(f"  Labels: {label_dir}")

    # Validate directories exist
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    image_files = sorted(image_dir.glob("*_0000.mha"))

    if not image_files:
        raise ValueError(f"No image files (*_0000.mha) found in {image_dir}")

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"

        if label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
            })
        else:
            print(f"⚠ Warning: Label not found for {patient_id}, skipping...")

    return data_dicts


def main():
    """Main training function."""

    # Parse arguments
    parser = create_config_parser("Phase 1: Organ Detection Training")
    args = parser.parse_args()

    # Load config with overrides
    config = load_config_from_args(args)

    # Resolve effective spacing: YAML/config takes priority, script default is fallback.
    # To experiment with isotropic (1,1,1): set target_spacing: [1.0, 1.0, 1.0] in YAML.
    effective_spacing = tuple(config.target_spacing) if config.target_spacing is not None else TARGET_SPACING
    config.target_spacing = effective_spacing  # keep config in sync for logging

    print("\n" + "="*80)
    print(" PHASE 1: ORGAN DETECTION TRAINING")
    print("="*80)
    print("\nObjective: Train organ model to Dice ≥ 0.85")
    print("Output: Trained organ model for Phase 2")
    print("="*80)

    # Print configuration
    config.print_summary()

    print("\n" + "="*80)
    print(" PREPARING DATA")
    print("="*80)

    # Determine data paths (priority: image_dir/label_dir > data_dir > default)
    data_dir = None
    image_dir = None
    label_dir = None

    if args.image_dir and args.label_dir:
        # Use separate image and label directories
        image_dir = Path(args.image_dir)
        label_dir = Path(args.label_dir)
    elif args.data_dir:
        # Use data directory with standard structure
        data_dir = Path(args.data_dir)
    else:
        # Use default data directory
        data_dir = Path("/Users/ravi/Downloads/PANTHER_Task2")

    # Get data dictionaries
    data_dicts = get_data_dicts(data_dir=data_dir, image_dir=image_dir, label_dir=label_dir)
    print(f"\nTotal cases: {len(data_dicts)}")

    # Split train/val
    split_idx = int(len(data_dicts) * config.train_val_split)
    train_dicts = data_dicts[:split_idx]
    val_dicts = data_dicts[split_idx:]

    print(f"Training cases: {len(train_dicts)}")
    print(f"Validation cases: {len(val_dicts)}")

    # Transformations
    print("foreground label = [2,1], background label = [0]")
    train_transforms = get_complete_training_transformations(
        patch_size=config.patch_size,
        target_spacing=effective_spacing,
        num_sample=config.num_samples,
        label=[1,2],  # Organ label
        enable_augmentation=config.use_augmentation,
    )

    # val_patch_transforms = get_complete_validation_transformations(
    #     patch_size=config.val_patch_size,
    #     target_spacing=TARGET_SPACING,
    #     label=2,
    #     enable_crop=True,
    #     num_sample=config.num_samples,
    # )

    val_full_transforms = get_complete_validation_transformations(
        patch_size=config.val_patch_size,
        target_spacing=effective_spacing,
        label=[1,2],
        enable_crop=False,
    )

    # Create datasets
    print("\nCreating datasets...")
    train_ds = CacheDataset(
        data=train_dicts,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    # val_ds_patches = CacheDataset(
    #     data=val_dicts,
    #     transform=val_patch_transforms,
    #     cache_rate=1.0,
    #     num_workers=config.num_workers,
    # )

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
        num_workers=0,
        collate_fn=list_data_collate,
        pin_memory=config.pin_memory,
    )

    # val_loader_patches = DataLoader(
    #     val_ds_patches,
    #     batch_size=config.batch_size,
    #     shuffle=False,
    #     num_workers=0,
    #     collate_fn=list_data_collate,
    #     pin_memory=config.pin_memory,
    # )

    val_loader_full = DataLoader(
        val_ds_full,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        # collate_fn=list_data_collate,
        pin_memory=config.pin_memory,
    )

    print("✓ Data preparation complete\n")

    # Create trainer (automatically selects standard or deep supervision based on config)
    print("="*80)
    print(" CREATING ORGAN TRAINER")
    print("="*80 + "\n")

    if config.use_deep_supervision:
        print(f"✓ Deep Supervision ENABLED")
        print(f"  Decoder stages: {config.decoder_stage_names}")
        print(f"  Decoder channels: {config.decoder_channels}")
        print(f"  Aux loss weights: {config.aux_loss_weights}")
        if config.pretrained_checkpoint:
            print(f"  Loading pretrained: {config.pretrained_checkpoint}")

    trainer = create_organ_trainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader_full,
        #val_loader_patches=val_loader_patches,
    )

    # Train
    print("\n" + "="*80)
    print(" STARTING TRAINING")
    print("="*80 + "\n")

    trainer.train()

    # Summary
    print("\n" + "="*80)
    print(" PHASE 1 TRAINING COMPLETE")
    print("="*80)
    print(f"\nOrgan Model Performance:")
    print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"  Target: Dice ≥ 0.85")
    if trainer.best_metric >= 0.85:
        print(f"  ✓ Target achieved! Ready for Phase 2")
    else:
        print(f"  ⚠ Below target. Consider training longer.")
    print(f"\nModel saved to: {config.get_checkpoint_dir() / 'best.pth'}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
