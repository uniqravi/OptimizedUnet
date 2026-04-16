#!/usr/bin/env python
"""
PANTHER Task 1: Organ Detection Training Script.

Task 1 differences from Task 2:
  - Image naming: {id}_{scan}_0000.mha (e.g., 10000_0001_0000.mha)
  - Label naming: {id}_{scan}.mha (e.g., 10000_0001.mha)
  - Inconsistent .mha metadata headers across files (requires SelectItemsd cleanup)

Usage:
    python examples/run_task1_organ_training.py \
        --config configs/task1_organ_config.yaml \
        --data_dir /path/to/PantherTask1

    # With overrides
    python examples/run_task1_organ_training.py \
        --config configs/task1_organ_config.yaml \
        --data_dir /path/to/PantherTask1 \
        --num_epochs 100 --batch_size 1 --use_augmentation false
"""

import sys
from pathlib import Path

# Add src to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
src_dir = project_root / "src"

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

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
from preprocessing.task1_transforms import (
    get_task1_training_transforms,
    get_task1_validation_transforms,
)

TARGET_SPACING = (1.0, 1.0, 3.0)  # Task-1 native Z spacing ~3mm (corrected from 2.0)


def get_data_dicts(data_dir: Path = None, image_dir: Path = None, label_dir: Path = None):
    """
    Get data dictionaries for PANTHER Task 1 dataset.

    Task 1 naming convention:
        Image: {id}_{scan}_0000.mha  (e.g., 10000_0001_0000.mha)
        Label: {id}_{scan}.mha       (e.g., 10000_0001.mha)

    Strips the _0000 channel suffix to derive the label filename.
    """
    if image_dir and label_dir:
        print(f"\nUsing direct image and label directories:")
        print(f"  Images: {image_dir}")
        print(f"  Labels: {label_dir}")
    else:
        if not data_dir:
            raise ValueError("Either data_dir or both image_dir and label_dir must be provided")
        image_dir = data_dir / "ImagesTr"
        label_dir = data_dir / "LabelsTr"
        print(f"\nUsing data directory structure:")
        print(f"  Data dir: {data_dir}")
        print(f"  Images: {image_dir}")
        print(f"  Labels: {label_dir}")

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    image_files = sorted(image_dir.glob("*_0000.mha"))

    if not image_files:
        raise ValueError(f"No image files (*_0000.mha) found in {image_dir}")

    data_dicts = []
    for img_path in image_files:
        # Strip _0000 channel suffix to get label name
        # 10000_0001_0000.mha → 10000_0001.mha
        label_stem = img_path.stem.removesuffix("_0000")
        label_path = label_dir / f"{label_stem}.mha"

        if label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
            })
        else:
            print(f"Warning: Label not found for {label_stem}, skipping...")

    return data_dicts


def main():
    """Main training function."""

    parser = create_config_parser("PANTHER Task 1: Organ Detection Training")
    args = parser.parse_args()
    config = load_config_from_args(args)

    # Resolve effective spacing: YAML/config takes priority, script default is fallback.
    # To experiment with isotropic (1,1,1): set target_spacing: [1.0, 1.0, 1.0] in YAML.
    effective_spacing = tuple(config.target_spacing) if config.target_spacing is not None else TARGET_SPACING
    config.target_spacing = effective_spacing  # keep config in sync for logging

    print("\n" + "="*80)
    print(" PANTHER TASK 1: ORGAN DETECTION TRAINING")
    print("="*80)
    print("\nObjective: Train organ model to Dice >= 0.85")
    print("="*80)

    config.print_summary()

    print("\n" + "="*80)
    print(" PREPARING DATA")
    print("="*80)

    data_dir = None
    image_dir = None
    label_dir = None

    if args.image_dir and args.label_dir:
        image_dir = Path(args.image_dir)
        label_dir = Path(args.label_dir)
    elif args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = Path("/Users/ravi/Downloads/PantherTask1")

    data_dicts = get_data_dicts(data_dir=data_dir, image_dir=image_dir, label_dir=label_dir)
    print(f"\nTotal cases: {len(data_dicts)}")

    split_idx = int(len(data_dicts) * config.train_val_split)
    train_dicts = data_dicts[:split_idx]
    val_dicts = data_dicts[split_idx:]

    print(f"Training cases: {len(train_dicts)}")
    print(f"Validation cases: {len(val_dicts)}")

    train_transforms = get_task1_training_transforms(
        patch_size=config.patch_size,
        target_spacing=effective_spacing,
        num_sample=config.num_samples,
        label=[2,1],
        enable_augmentation=config.use_augmentation,
    )

    val_full_transforms = get_task1_validation_transforms(
        target_spacing=effective_spacing,
        label=[2,1],
    )

    print("\nCreating datasets...")
    train_ds = CacheDataset(
        data=train_dicts,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    val_ds_full = CacheDataset(
        data=val_dicts,
        transform=val_full_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=list_data_collate,
        pin_memory=config.pin_memory,
    )

    val_loader_full = DataLoader(
        val_ds_full,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=config.pin_memory,
    )

    print("Data preparation complete\n")

    print("="*80)
    print(" CREATING ORGAN TRAINER")
    print("="*80 + "\n")

    if config.use_deep_supervision:
        print(f"Deep Supervision ENABLED")
        print(f"  Decoder stages: {config.decoder_stage_names}")
        print(f"  Decoder channels: {config.decoder_channels}")
        print(f"  Aux loss weights: {config.aux_loss_weights}")
        if config.pretrained_checkpoint:
            print(f"  Loading pretrained: {config.pretrained_checkpoint}")

    trainer = create_organ_trainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader_full,
    )

    print("\n" + "="*80)
    print(" STARTING TRAINING")
    print("="*80 + "\n")

    trainer.train()

    print("\n" + "="*80)
    print(" TASK 1 TRAINING COMPLETE")
    print("="*80)
    print(f"\nOrgan Model Performance:")
    print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"  Target: Dice >= 0.85")
    if trainer.best_metric >= 0.85:
        print(f"  Target achieved! Ready for Phase 2")
    else:
        print(f"  Below target. Consider training longer.")
    print(f"\nModel saved to: {config.get_checkpoint_dir() / 'best.pth'}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
